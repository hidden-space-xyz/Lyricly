static __device__ __forceinline__ void cubic(float u, float* w) {
    const float a = -0.75f;
    float far = u + 1, near = 1 - u;
    w[0] = ((a * far - 5 * a) * far + 8 * a) * far - 4 * a;
    w[1] = ((a + 2) * u - (a + 3)) * u * u + 1;
    w[2] = ((a + 2) * near - (a + 3)) * near * near + 1;
    far = 2 - u;
    w[3] = ((a * far - 5 * a) * far + 8 * a) * far - 4 * a;
}

extern "C" __global__ void shake(float* output, Image image, Image n3, int rows, int columns, double offset_x, double offset_y, double tilt, double heat, double rise) {
    PIXEL(rows, columns)
    float px = (column + 0.5f) / DENSITY, py = (row + 0.5f) / DENSITY, dx = (px - CX) * 0.9945f, dy = (py - H / 2) * 0.9945f;
    float x = CX + dx - dy * (float)tilt + (float)offset_x, y = H / 2 + dy + dx * (float)tilt + (float)offset_y;
    if (heat > 0.02) {
        float above = smoothstep(WATERLINE + 6.0f, WATERLINE - 40.0f, py) * (float)heat;
        if (above > 0) {
            x += sample_noise(n3, px / 1300, py / 1000 + (float)rise) * above;
            y += sample_noise(n3, px / 1300 + 0.5f, py / 1000 + (float)rise) * above * 0.6f;
        }
    }
    x = clamp(x * DENSITY - 0.5f, 0.0f, columns - 1.0f);
    y = clamp(y * DENSITY - 0.5f, 0.0f, rows - 1.0f);
    int i = (int)x, j = (int)y;
    float across[4], down[4];
    cubic(x - i, across);
    cubic(y - j, down);
    Color total = rgb(0, 0, 0);
    for (int v = 0; v < 4; v++) {
        int line = min(max(j + v - 1, 0), rows - 1) * columns;
        for (int u = 0; u < 4; u++) total = total + pixel(image, size, line + min(max(i + u - 1, 0), columns - 1)) * (across[u] * down[v]);
    }
    store(output, size, index, rgb(fmaxf(total.r, 0.0f), fmaxf(total.g, 0.0f), fmaxf(total.b, 0.0f)));
}

static __device__ __forceinline__ float curve(float x) {
    x = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    return x <= 0.0031308f ? x * 12.92f : 1.055f * powf(x, 1 / 2.4f) - 0.055f;
}

static __device__ __forceinline__ unsigned char quantize(float x) { return (unsigned char)(saturate(x) * 255 + 0.5f); }

extern "C" __global__ void develop(
    unsigned char* output, Image image, Image halo, int halo_rows, int halo_columns, Image wide, int wide_rows, int wide_columns, Image grain, Image dither, int rows, int columns, double exposure
) {
    PIXEL(rows, columns)
    float x = (column + 0.5f) / DENSITY, y = (row + 0.5f) / DENSITY, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows;
    Color c = pixel(image, size, index) + sample_image(halo, halo_rows, halo_columns, u * halo_columns, v * halo_rows) + sample_image(wide, wide_rows, wide_columns, u * wide_columns, v * wide_rows);
    float vignette = 1 - 0.40f * saturate(powf(square((x - CX) / (W * 0.66f)) + square((y - H * 0.50f) / (H * 0.84f)), 1.5f));
    c = c * (vignette * (float)exposure);
    float gray = c.r * 0.2126f + c.g * 0.7152f + c.b * 0.0722f;
    c = rgb(curve(fmaxf(mix(gray, c.r, 1.07f), 0.0f)), curve(fmaxf(mix(gray, c.g, 1.07f), 0.0f)), curve(fmaxf(mix(gray, c.b, 1.07f), 0.0f)));
    float noise = grain[index] * (0.0042f * (1 - 0.6f * ((c.r + c.g + c.b) / 3)));
    Color fine = pixel(dither, size, index);
    output[3 * index] = quantize(c.r + noise + (fine.r - 0.5f) / 255);
    output[3 * index + 1] = quantize(c.g + noise + (fine.g - 0.5f) / 255);
    output[3 * index + 2] = quantize(c.b + noise + (fine.b - 0.5f) / 255);
}
