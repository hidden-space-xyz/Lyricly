extern "C" __global__ void air(
    float* output, Image stars, Image corona, Image moons, Image rhos, Image clouds, Image xs, Image hs, Image palette, Image layers, int layer_rows,
    Image trail, int has_trail, Image bolt, double flash_level, Image n1, Image n3, int rows, int columns, double time, double heat_level, double light_level, double swell
) {
    PIXEL(rows, columns)
    float t = time, heat = heat_level, light = light_level, flash = flash_level;
    float x = xs[index], h = hs[row], rho = rhos[index], moon = moons[index];
    Color tone = load(palette), zenith = load(palette + 3), horizon = load(palette + 6), ambient = load(palette + 9), cloud = pixel(clouds, size, index);
    float distance = fabsf(rho - 1) * DISC_RADIUS / FOCAL, far = smoothstep(1.35f, 3.2f, rho);
    float phase = (0.085f + 0.95f * expf(-distance / 0.085f) + 0.30f * expf(-distance / 0.30f)) * (1 - 0.70f * moon);
    Color sky = zenith * (1 - 0.35f * far) + horizon * expf(-h / 175) + pixel(stars, size, index) * ((1 - 0.55f * heat) * smoothstep(6.0f, 150.0f, h) * mix(0.80f, 3.4f, far));
    Color veiled = horizon * (0.08f + 0.55f * expf(-h / 80)) + zenith * 0.30f;
    sky = sky * (1 - moon) + veiled * moon;
    if (has_trail) sky = sky + pixel(trail, size, index) * smoothstep(10.0f, 90.0f, h);
    float clear = (1 - 0.985f * smoothstep(1.012f, 0.915f, rho)) * (1 - 0.62f * smoothstep(230.0f, 600.0f, h));
    float opaque = (1 - cloud.b) * clear, through = 1 - opaque * mix(0.22f, 0.88f, smoothstep(1.02f, 1.55f, rho));
    float below = expf(-h / 78) * 0.36f * (1 - 0.8f * fminf(heat * 2.5f, 1.0f));
    Color glow = pixel(corona, size, index) * rgb(expf(-below * 0.30f), expf(-below * 0.86f), expf(-below * 1.62f));
    Color image = sky * (1 - opaque) + glow * (0.82f * through) + (tone * (light * cloud.r * phase * 0.62f) + ambient * (cloud.g * 1.25f)) * clear;
    if (flash > 0) image = image + rgb(1.0f, 0.90f, 1.12f) * (bolt[index] * 0.62f * (1 - moon)) + rgb(0.10f, 0.075f, 0.11f) * (cloud.g * clear * flash);
    float cap = layer_rows / DENSITY;
    if (h <= cap) {
        const float hazes[3] = {0.62f, 0.36f, 0.10f}, rims[3] = {0.20f, 0.13f, 0.05f};
        float side = fabsf(x), focus = expf(-square((side - DISC_RADIUS) / 330)) * smoothstep(DISC_RADIUS * 0.99f - 6, DISC_RADIUS * 1.04f + 8, side) * light;
        for (int k = 0; k < 3; k++) {
            float px = (x + CX) * DENSITY, py = (cap - h) * DENSITY;
            float m = sample_plane(layers + k * layer_rows * columns, layer_rows, columns, px, py), edge = sample_plane(layers + (k + 3) * layer_rows * columns, layer_rows, columns, px, py);
            Color tint = zenith * 0.55f + horizon * (hazes[k] * (0.55f + 0.45f * expf(-h / 60))) + tone * (edge * focus * rims[k]);
            image = image * (1 - m) + tint * m;
        }
        float bank = sample_noise(n1, x / 2600 + t * 0.0042f, h / 900 + t * 0.0010f) + 0.55f * sample_noise(n3, x / 3100 - t * 0.0030f, h / 760);
        float gauze = smoothstep(-0.5f, 1.9f, bank) * expf(-powf(fmaxf(h, 0.0f) / 34, 1.3f)) * mix(0.62f, 0.34f, fminf((float)swell, 1.0f));
        image = image * (1 - gauze) + (horizon * 1.25f + tone * (0.035f * focus)) * gauze;
    }
    store(output, size, index, image);
}

extern "C" __global__ void integrate(
    float* output, float* mirror, Image shared, Image moons, Image words, Image average, int average_rows, int average_columns, Image shadows, int shadow_rows, int shadow_columns,
    Image soft, Image n1, Image n3, Image tone_color, int rows, int columns, double time, double fire_level, double light_level, double zoom, double drift
) {
    PIXEL(rows, columns)
    float t = time, fire = fminf((float)fire_level, 1.0f), light = light_level, wind = drift, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows;
    Image reflected = words + 4 * size;
    Color tone = load(tone_color), scene = pixel(shared, size, index), ambient = sample_image(average, average_rows, average_columns, u * average_columns, v * average_rows);
    float ta = words[3 * size + index], ra = reflected[3 * size + index], ax = (column + 0.5f) / DENSITY - CX, ay = WATERLINE - (row + 0.5f) / DENSITY;
    float level = (ambient.r + ambient.g + ambient.b) / 3 + 0.010f;
    Color tint = rgb(clamp(ambient.r / level, 0.0f, 2.0f), clamp(ambient.g / level, 0.0f, 2.0f), clamp(ambient.b / level, 0.0f, 2.0f)), white = rgb(1, 1, 1);
    int shadow_size = shadow_rows * shadow_columns;
    float above = sample_plane(shadows, shadow_rows, shadow_columns, u * shadow_columns, v * shadow_rows);
    float under = sample_plane(shadows + shadow_size, shadow_rows, shadow_columns, u * shadow_columns, v * shadow_rows);
    store(mirror, size, index, scene * ((1 - 0.72f * smoothstep(0.0f, 0.28f, under)) * (1 - ra)) + pixel(reflected, size, index) * mix(white, tint, 0.20f) * 0.95f);
    float gx = column > 0 && column < columns - 1 ? soft[index + 1] - soft[index - 1] : 0, gy = row > 0 && row < rows - 1 ? soft[index + columns] - soft[index - columns] : 0;
    float r = sqrtf(ax * ax + ay * ay) + 1, radius = DISC_RADIUS * (float)zoom;
    float side = radius > r ? 1.0f : radius < r ? -1.0f : 0.0f, facing = -(gx * ax - gy * ay) / r * side * 2.6f * DENSITY, near = expf(-square((r - radius) / 230));
    float grain = 0.94f + 0.06f * tanhf(1.5f * sample_noise(n3, ax / 610, ay / 330));
    Color lettering = pixel(words, size, index) * mix(white, tint, 0.16f) * ((0.86f + 0.16f * fire) * grain * (1 + 0.38f * clamp(facing, -1.0f, 0.0f)));
    lettering = lettering + tone * (saturate(facing) * (0.16f + 0.85f * near) * ta * 0.62f * light);
    float outside = 1 - moons[index], gauze = 0.5f + 0.5f * tanhf(1.5f * sample_noise(n1, ax / W * 1.1f - wind * 0.000030f, ay / WATERLINE * 1.2f + t * 0.008f));
    float visible = 1 - (0.02f + 0.11f * gauze), shade = 1 - (0.42f + 0.555f * outside) * smoothstep(0.0f, mix(0.26f, 0.15f, outside), above);
    store(output, size, index, scene * (shade * (1 - ta * visible)) + lettering * visible);
}

extern "C" __global__ void reeds(
    float* image, Image leaves, int leaf_rows, int leaf_columns, int reach, Image stretches, Image hs, Image tone_color, Image horizon_color, Image n3, int first_row, int first_reed_row,
    int frame_rows, int rows, int columns, double wind_level, double wind_phase, double hit, double gust_level, double light_level
) {
    PIXEL(rows, columns)
    row += first_row;
    size = frame_rows * columns;
    index = row * columns + column;
    float w = wind_level, wp = wind_phase, gust = gust_level, light = light_level, px = (column + 0.5f) / DENSITY, py = (row + 0.5f) / DENSITY;
    Color tone = load(tone_color), horizon = load(horizon_color), c = pixel(image, size, index), black = rgb(0.0009f, 0.0012f, 0.0014f) + horizon * 0.035f;
    if (row >= first_reed_row) {
        float x = CX + (px - CX) * stretches[row], y = WATERLINE - hs[row], rise = powf(saturate((H + 30 - y) / REED_HEIGHT), 1.8f);
        for (int k = 0; k < 6; k++) {
            int side = k / 3, layer = k % 3;
            if (side ? column < columns - reach : column >= reach) continue;
            float f = 1.7f * layer + 0.9f * side;
            float breeze = sinf(wp - x / 170 + f) + 0.42f * sinf(wp * 1.9f - x / 95 + 2.1f * f) + (0.14f + 0.30f * w) * sinf(wp * 4.6f - x / 58 + 3.3f * f);
            float lean = (6 + 150 * powf(w, 1.6f)) * (gust + 0.10f * (float)hit) * (1 + 0.10f * layer), sway = (13 + 34 * w + 4 * layer) * gust * breeze + lean;
            float xo = x - sway * rise + 40 * w + 34 + side * (REED_WIDTH - W - 60), yo = y - (H - REED_HEIGHT) - 40 - 0.17f * fabsf(sway) * rise;
            float a = sample_ink(leaves + k * leaf_rows * leaf_columns, leaf_rows, leaf_columns, xo / REED_WIDTH * leaf_columns, yo / REED_HEIGHT * leaf_rows);
            c = c * (1 - a) + (black + tone * ((0.0025f + 0.0020f * layer) * light * rise)) * a;
        }
    }
    if (w > 0.25f && row < MIST_END) {
        float u = px / 5200 - wp * 0.060f, v = py / 760;
        float wisp = sample_noise(n3, u, v) + 0.5f * sample_noise(n3, u * 2.4f - wp * 0.05f, v * 1.9f + 0.3f);
        wisp = smoothstep(0.5f, 2.4f, wisp) * expf(-square((py - WATERLINE - 6) / 62)) * (smoothstep(0.25f, 1.0f, w) * 0.30f);
        c = c * (1 - wisp) + (tone * (0.10f * light) + horizon * 0.9f) * wisp;
    }
    store(image, size, index, c);
}
