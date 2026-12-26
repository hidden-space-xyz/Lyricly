extern "C" __global__ void loft(float* output, int rows, int columns) {
    PIXEL(rows, columns)
    const int steps = 96;
    float a = HULL_LEFT + (column + 0.5f) * HULL_STEP, c = HULL_BASE + (row + 0.5f) * HULL_RISE, e = 0.02f, top = sheer(a);
    float da = clamp((breadth(a + e, c) - breadth(a - e, c)) / (2 * e), -5.0f, 5.0f), dc = clamp((breadth(a, c + e) - breadth(a, c - e)) / (2 * e), -5.0f, 5.0f);
    float before = fmaxf(breadth(a, 0.001f), 0.0f), length = 0, reached = 0;
    for (int k = 1; k <= steps; k++) {
        float level = top * k / steps, b = fmaxf(breadth(a, level), 0.0f), piece = sqrtf(square(b - before) + square(top / steps)), from = top * (k - 1) / steps;
        reached += piece * saturate((c - from) / (top / steps));
        length += piece;
        before = b;
    }
    output[index] = breadth(a, c);
    output[size + index] = 1 / sqrtf(1 + da * da + dc * dc);
    output[2 * size + index] = reached / length;
    output[3 * size + index] = length;
}

extern "C" __global__ void raise(float* output, Image hull, Image ship, Image state, int rows, int columns) {
    PIXEL(rows, columns)
    float x, z;
    place(row, column, rows, columns, &x, &z);
    output[index] = sand(hull, ship, state, x, z);
}

extern "C" __global__ void probe(float* output, Image points, Image hull, Image ship, Image state, int count) {
    POINT(count)
    output[index] = bare(state, points[3 * index], points[3 * index + 2]);
}

extern "C" __global__ void lighten(float* output, Image map, int rows, int columns) {
    PIXEL(rows, columns)
    float x, z, light = 1, open = 0;
    place(row, column, rows, columns, &x, &z);
    float w = z + SHIFT, y = ground(map, x, z);
    Vec to = moon();
    float flat = sqrtf(to.x * to.x + to.z * to.z), rise = to.y / flat;
    for (float s = 0.004f * w; s < 900 && light > 0; s *= 1.10f) {
        float gap = y + 0.0012f * w + rise * s - ground(map, x + to.x / flat * s, z + to.z / flat * s);
        light = fminf(light, 0.5f + 0.5f * gap / (0.022f * s + 0.0006f * w));
    }
    light = saturate(light);
    for (int k = 0; k < 8; k++) {
        float a = 0.7853982f * (k + chance(column, row, k)), sine = 0;
        for (float s = 0.012f * w; s < 0.9f * w; s *= 1.8f) {
            float slope = (ground(map, x + cosf(a) * s, z + sinf(a) * s) - y) / s;
            sine = fmaxf(sine, slope / sqrtf(1 + slope * slope));
        }
        open += 1 - sine;
    }
    output[index] = light * light * (3 - 2 * light);
    output[size + index] = open / 8;
}

extern "C" __global__ void skim(float* output, Image map, int rows, int columns) {
    PIXEL(rows, columns)
    float x, z;
    place(row, column, rows, columns, &x, &z);
    float step = 0.010f * (z + SHIFT) + 0.10f, height = ground(map, x, z);
    for (int k = 1; k < 56; k++) height = fmaxf(height, ground(map, x - k * step, z) - 0.075f * k * step - 0.02f);
    output[index] = height;
}
