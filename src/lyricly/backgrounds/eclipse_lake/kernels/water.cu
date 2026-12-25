static __device__ __forceinline__ float mip_level(int c, float footprint) { return fminf(log2f(fmaxf(footprint / (TILE[c] / WAVES), 1.0f)), MIP_LEVELS - 1.0f); }

struct Tap {
    int offset, below;
    float a, b, c;

    __device__ __forceinline__ Tap(int k, float x, float z, float level) {
        float u = wrap((x * COSINE[k] + z * SINE[k]) / TILE[k]) * WAVES, v = wrap((-x * SINE[k] + z * COSINE[k]) / TILE[k]) * WAVES;
        int i = min((int)u, WAVES - 1), j = min((int)v, WAVES - 1), l = (int)level, side = WAVES + 1;
        offset = (l * side + j) * side + i;
        below = l < MIP_LEVELS - 1 ? side * side : 0;
        a = u - i;
        b = v - j;
        c = level - l;
    }

    __device__ __forceinline__ float read(Image field, int channel) const {
        const int side = WAVES + 1;
        Image p = field + channel * MIP_LEVELS * side * side + offset;
        return mix(bilinear(p, side, 1, 1, a, b), bilinear(p + below, side, 1, 1, a, b), c);
    }
};

extern "C" __global__ void find_surface(float* output, Image xs, Image ys, Image swell, Image chop, int rows, int columns, int full_columns, double crest, double pixel_density) {
    PIXEL(rows, columns)
    const int steps = 20;
    Image fields[2] = {swell, chop};
    float peak = crest, x = xs[2 * row * full_columns + 2 * column] / FOCAL, slope = ys[2 * row] / FOCAL;
    float nearest = (EYE_HEIGHT - peak) / slope, farthest = (EYE_HEIGHT + peak) / slope, dz = (farthest - nearest) / steps;
    float z_before = nearest, d_before = peak, solution = farthest;
    for (int k = 0; k <= steps; k++) {
        float z = nearest + dz * k, footprint = dz * 0.6f + z / FOCAL * 2 / (float)pixel_density, height = 0;
        for (int c = 0; c < 2; c++) height += Tap(c, x * z, z, mip_level(c, footprint)).read(fields[c], 0);
        float d = EYE_HEIGHT - slope * z - height / (1 + square(z / 260));
        if (d <= 0) {
            solution = z_before + (z - z_before) * saturate(d_before / (d_before - d + 1e-6f));
            break;
        }
        z_before = z;
        d_before = d;
    }
    output[index] = solution;
}

extern "C" __global__ void refine_surface(float* output, Image coarse, Image xs, Image ys, Image swell, Image chop, int rows, int columns, int coarse_rows, int coarse_columns, double pixel_density) {
    PIXEL(rows, columns)
    Image fields[2] = {swell, chop};
    float u = fmaxf((column + 0.5f) * ((float)coarse_columns / columns) - 0.5f, 0.0f), v = fmaxf((row + 0.5f) * ((float)coarse_rows / rows) - 0.5f, 0.0f);
    int i = min((int)u, coarse_columns - 1), j = min((int)v, coarse_rows - 1);
    float z = bilinear(coarse + j * coarse_columns + i, coarse_columns, i + 1 < coarse_columns, j + 1 < coarse_rows, u - i, v - j);
    float dx = xs[index] / FOCAL, slope = ys[row] / FOCAL;
    for (int turn = 0; turn < 3; turn++) {
        float footprint = (z / FOCAL * 2 + z * z / (FOCAL * EYE_HEIGHT) * 0.22f) / (float)pixel_density, fade = 1 / (1 + square(z / 260)), height = 0, gradient = 0;
        for (int c = 0; c < 2; c++) {
            Tap tap(c, dx * z, z, mip_level(c, footprint));
            float across = tap.read(fields[c], 1), along = tap.read(fields[c], 2);
            height += tap.read(fields[c], 0);
            gradient += (across * COSINE[c] - along * SINE[c]) * dx + across * SINE[c] + along * COSINE[c];
        }
        float missing = EYE_HEIGHT - slope * z - height * fade, advance = missing / fmaxf(slope + gradient * fade, slope * 0.45f);
        z += clamp(advance, -z * 0.06f, z * 0.06f) * (turn ? 1.0f : 0.8f);
    }
    output[index] = z;
}

extern "C" __global__ void shade(
    float* output, Image xs, Image ys, Image distances, Image depths, Image swell, Image chop, Image ripples, Image removed, Image mirror0, Image mirror1, Image mirror2, Image mirror3,
    Image n1, Image n3, Image tone_color, Image horizon_color, Image drops, int drop_count, int rows, int columns, int mirror_rows, int mirror_columns,
    double time, double pixel_density, double camera_angle, double swell_strength, double heat_level, double silt, double light_level, double rms_height, double rms_curvature
) {
    PIXEL(rows, columns)
    const float taps[4] = {-0.42f, -0.14f, 0.14f, 0.42f};
    Image fields[3] = {swell, chop, ripples}, mirrors[4] = {mirror0, mirror1, mirror2, mirror3};
    Color tone = load(tone_color), horizon = load(horizon_color);
    float t = time, scale = pixel_density, angle = camera_angle, strength = swell_strength, heat = heat_level, light = light_level, storm = fminf(strength, 1.0f);
    float x = xs[index], y = ys[row], z = distances[index], dz = depths[index], dirx = x / FOCAL, diry = -y / FOCAL;
    float footprint = fmaxf(z / FOCAL / scale * 1.6f, dz * mix(0.24f, 0.42f, storm));
    float slope_x[4] = {0, 0, 0, 0}, slope_z[4] = {0, 0, 0, 0}, curvature = 0, height = 0, loss = 0;
    for (int c = 0; c < 3; c++) {
        float level = mip_level(c, footprint);
        for (int k = 0; k < 4; k++) {
            float zz = z + dz * taps[k];
            Tap tap(c, dirx * zz, zz, level);
            float across = tap.read(fields[c], 1), along = tap.read(fields[c], 2);
            slope_x[k] += across * COSINE[c] - along * SINE[c];
            slope_z[k] += across * SINE[c] + along * COSINE[c];
            if (c < 2) {
                height += tap.read(fields[c], 0) / 4;
                curvature += tap.read(fields[c], 3) / 4;
            }
        }
        int l = (int)level;
        loss += mix(removed[c * MIP_LEVELS + l], removed[c * MIP_LEVELS + min(l + 1, MIP_LEVELS - 1)], level - l);
    }
    float sx = 0, sz = 0, spread = 0;
    for (int k = 0; k < 4; k++) {
        sx += slope_x[k] / 4;
        sz += slope_z[k] / 4;
        spread += square(slope_z[k]) / 4;
    }
    loss = loss * 0.5f + fmaxf(spread - sz * sz, 0.0f);
    for (int k = 0; k < drop_count; k++) {
        Image q = drops + 4 * k;
        float rx = dirx * z - q[0], rz = z - q[1], r = sqrtf(rx * rx + rz * rz) + 1e-3f, u = r - 0.62f * q[2], v = r - 0.42f * q[2];
        float train = sinf(26 * u) * expf(-square(u / 0.16f)) + 0.6f * sinf(17 * v) * expf(-square(v / 0.20f));
        float wave = train * (q[3] * 0.085f * expf(-0.75f * q[2])) / sqrtf(1 + 2.2f * r) * expf(-0.5f * square(26 * dz * 0.45f)) / r;
        sx += wave * rx;
        sz += wave * rz;
    }
    float nn = 1 / sqrtf(1 + sx * sx + sz * sz), dn = 1 / sqrtf(1 + dirx * dirx + diry * diry);
    float cosine = saturate(-(-dirx * sx + diry - sz) * nn * dn);
    float rx = dirx * dn - 2 * cosine * nn * sx, ry = diry * dn + 2 * cosine * nn, rz = fmaxf(dn - 2 * cosine * nn * sz, 0.06f);
    float eh = FOCAL * ry / rz * SQUASH, below = smoothstep(14.0f, -80.0f, eh);
    if (eh < 0) eh *= -0.35f;
    float roughness = FOCAL * mix(1.3f, 2.9f, fminf(strength * 1.6f, 1.0f)) * sqrtf(loss);
    float ex = CX + FOCAL * rx / rz, ey = WATERLINE - eh;
    if (angle != 0) {
        float b = atanf(eh / FOCAL), lens = clamp(b - angle, -1.4f, 1.4f);
        ex = CX + FOCAL * rx / rz * cosf(b) / cosf(lens);
        ey = WATERLINE - FOCAL * tanf(lens);
    }
    float blurred = fminf(log2f(fmaxf(roughness / 3, 1.0f)), 6.0f) / 2;
    Color reflection = rgb(0, 0, 0);
    for (int k = 0; k < 4; k++) {
        float weight = 1 - fabsf(blurred - k);
        int f = 1 << k;
        if (weight > 0) reflection = reflection + sample_image(mirrors[k], (mirror_rows + f - 1) / f, (mirror_columns + f - 1) / f, ex / f * scale, ey / f * scale) * weight;
    }
    reflection = reflection * ((1 - 0.94f * smoothstep(WATERLINE * 0.55f, WATERLINE * 1.10f, eh)) * (1 - 0.72f * below));
    float fresnel = 0.02f + 0.98f * powf(1 - cosine, 3.6f), near = expf(-square(x / (520 + 0.9f * y)));
    Color deep = mix(rgb(0.0010f, 0.0052f, 0.0072f), rgb(0.0062f, 0.0022f, 0.0020f), heat), mud = mix(rgb(0.017f, 0.010f, 0.004f), rgb(0.016f, 0.0034f, 0.0014f), heat);
    float murk = (float)silt * (0.45f + 0.40f * tanhf(1.3f * sample_noise(n1, dirx * z * 0.030f + 0.004f * t, z * 0.030f - 0.006f * t)));
    Color body = mix(deep, mud, clamp(murk, 0.0f, 0.8f)) * (0.55f + 0.85f * near * light);
    float crest = saturate(height / (2.2f * (float)rms_height + 0.02f));
    float translucent = powf(crest, 1.6f) * (0.35f + 0.65f * saturate(sz * 3.2f)) * smoothstep(0.15f, 0.9f, strength);
    body = body + tone * mix(rgb(0.030f, 0.070f, 0.070f), rgb(0.050f, 0.017f, 0.006f), heat) * (translucent * light * (0.35f + near));
    Color water = body * (1 - fresnel) + reflection * fresnel;
    if (strength > 0.45f) {
        float across = dirx * z, edge = curvature / (float)rms_curvature;
        float fine = 1 - 1.5f * fabsf(sample_noise(n3, across * 0.21f - 0.012f * t, z * 0.21f + 0.010f * t));
        float thread = 1 - 1.3f * fabsf(sample_noise(n3, across * 0.63f + 0.2f, z * 0.63f - 0.020f * t));
        float lace = square(saturate(fine)) * (0.35f + 0.65f * saturate(thread));
        float foam = smoothstep(1.9f, 4.6f, edge) * (0.15f + 0.85f * lace) + 0.16f * lace * smoothstep(0.5f, 2.6f, edge);
        foam = clamp(foam * smoothstep(0.45f, 1.05f, strength) * expf(-square(z * z / (FOCAL * EYE_HEIGHT))), 0.0f, 0.60f);
        water = water * (1 - foam) + (tone * (0.055f + 0.26f * near * light) + horizon * 0.6f) * foam;
    }
    float veil = (1 - expf(-powf(z / mix(420.0f, 170.0f, storm), 1.3f))) * mix(0.42f, 0.80f, storm);
    store(output, size, index, water * (1 - veil) + horizon * ((0.65f + 0.35f * light) * veil));
}

extern "C" __global__ void spectrum(float* output, Image kxs, Image kzs, Image squares, Image frequencies, Image randoms, Image calms, Image storms, Image filters, int rows, int columns, double time, double calm, double storm) {
    PIXEL(rows, columns)
    const int channel = MIP_LEVELS * size;
    for (int c = 0; c < 3; c++) {
        int k = c * size + index;
        float amplitude = sqrtf((float)(calm * calm) * calms[k] + (float)(storm * storm) * storms[k]), phase = -frequencies[k] * (float)time;
        float cosine = cosf(phase), sine = sinf(phase), a = randoms[2 * k] * amplitude, b = randoms[2 * k + 1] * amplitude;
        float real = a * cosine - b * sine, imaginary = a * sine + b * cosine;
        for (int l = 0; l < MIP_LEVELS; l++) {
            float filter = filters[(c * MIP_LEVELS + l) * size + index], re = real * filter, im = imaginary * filter;
            float* out = output + 2 * ((size_t)(4 * c * channel) + l * size + index);
            out[0] = re;
            out[1] = im;
            out[2 * channel] = -kxs[k] * im;
            out[2 * channel + 1] = kxs[k] * re;
            out[4 * channel] = -kzs[k] * im;
            out[4 * channel + 1] = kzs[k] * re;
            out[6 * channel] = squares[k] * re;
            out[6 * channel + 1] = squares[k] * im;
        }
    }
}
