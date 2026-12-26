struct View {
    float x, h;
};

static __device__ __forceinline__ View look(Image stretches, Image hs, int row, int column) { return {((column + 0.5f) / DENSITY - CX) * stretches[row], hs[row]}; }

static __device__ __forceinline__ float halo(float x, float h) {
    float r = sqrtf(square(x - LIGHT_X) + square(h - LIGHT_H));
    return 0.95f * expf(-r / 34) + 0.42f * expf(-r / 105) + 0.17f * expf(-r / 290) + 0.055f * expf(-r / 800);
}

extern "C" __global__ void backdrop(
    float* output, Image stars, Image clouds, int sky_rows, Image trail, int has_trail, Image ground, int ground_rows, int ground_columns, double left, double top,
    Image plume, int plume_rows, int plume_columns, Image stretches, Image hs, Image palette, Image n1, Image n3, int rows, int columns, double time, double light_level, double storm_level, double drift
) {
    PIXEL(rows, columns)
    float t = time, light = light_level, storm = storm_level, d = drift;
    View at = look(stretches, hs, row, column);
    float x = at.x, h = at.h, glow = halo(x, h);
    Color tone = load(palette), zenith = load(palette + 3), horizon = load(palette + 6), fill = load(palette + 9), ambient = load(palette + 12), powder = load(palette + 15);
    Color image = zenith + horizon * (expf(-fmaxf(h, 0.0f) / 360) + 0.35f * expf(-fmaxf(h, 0.0f) / 1100));
    if (row < sky_rows) {
        int sky_size = sky_rows * columns;
        Color cloud = pixel(clouds, sky_size, index);
        float clear = 1 - 0.80f * saturate(storm), cloudy = 1 - 0.86f * smoothstep(250.0f, 640.0f, h);
        cloud = rgb(cloud.r * cloudy, cloud.g * cloudy, mix(1.0f, cloud.b, cloudy));
        image = image + pixel(stars, sky_size, index) * (smoothstep(60.0f, 420.0f, h) * clear * clear);
        if (has_trail) image = image + pixel(trail, sky_size, index) * smoothstep(10.0f, 90.0f, h);
        image = image * mix(1.0f, cloud.b, 0.86f) + tone * (light * cloud.r * (0.10f + 1.7f * glow)) + ambient * (cloud.g * 0.90f);
        image = image + tone * (glow * light * mix(0.72f, 1.0f, cloud.b));
    }
    float gx = (x - (float)left) * DENSITY, gy = ((float)top - h) * DENSITY;
    int ground_size = ground_rows * ground_columns;
    float cover = gy < 0 ? 0.0f : sample_plane(ground, ground_rows, ground_columns, gx, gy);
    if (cover > 0) {
        float key = sample_plane(ground + ground_size, ground_rows, ground_columns, gx, gy), side = sample_plane(ground + 2 * ground_size, ground_rows, ground_columns, gx, gy);
        float sky = sample_plane(ground + 3 * ground_size, ground_rows, ground_columns, gx, gy), distance = expf(sample_plane(ground + 4 * ground_size, ground_rows, ground_columns, gx, gy));
        bool field = distance < 1000;
        Color c = tone * (key * light * (field ? 0.15f : 0.80f)) + fill * (side * (field ? 0.55f : 1.0f)) + ambient * (sky * (field ? 1.2f : 1.0f));
        float air = field ? 0.0f : 1 - expf(-distance * (0.000020f + 0.000030f * storm) * (1 + 1.4f * expf(-fmaxf(h, 0.0f) / 150)));
        c = c * (1 - air) + (horizon * (0.62f + 0.5f * expf(-fmaxf(h, 0.0f) / 200)) + tone * (0.10f * glow * light)) * air;
        if (field) {
            float z = distance, wx = x / FOCAL * z, slide = d * 0.55f;
            float streak = sample_noise(n1, (wx - slide) / 34 + 0.004f * z, z / 5.5f + 0.35f * sample_noise(n1, (wx - slide) / 120, z / 60)) + 0.6f * sample_noise(n3, (wx - 1.3f * slide) / 21, z / 3.1f);
            float blown = smoothstep(0.0f, 2.3f, streak + 1.7f * storm - 0.55f) * saturate(1.5f * storm) * mix(0.45f, 1.0f, smoothstep(5.0f, 22.0f, z)) * 0.88f;
            c = c * (1 - blown) + (powder * 1.15f + ambient * 0.8f + tone * (0.022f * light)) * blown;
        }
        image = image * (1 - cover) + c * cover;
        if (!field) {
            float bank = sample_noise(n1, x / 2300 - d * 0.00006f - t * 0.0016f, h / 620 + t * 0.0008f) + 0.5f * sample_noise(n3, x / 2700 - d * 0.0001f, h / 700);
            float mist = saturate((0.72f + 0.20f * bank) * expf(-powf(fmaxf(h + 40, 0.0f) / (105 + 22 * bank), 1.5f)));
            image = image * (1 - mist) + (horizon * 1.10f + powder * 0.10f + tone * (0.10f * glow * light)) * mist;
        }
    }
    float a = saturate(sample_plane(plume, plume_rows, plume_columns, (x - (float)left) / PLUME_STEP, (PLUME_TOP - h) / PLUME_STEP));
    if (h > 0 && h < PLUME_TOP) image = image * (1 - 0.75f * a) + (tone * (light * (0.030f + 1.25f * glow)) + powder * 0.55f) * a;
    store(output, size, index, image);
}

extern "C" __global__ void blend(
    float* output, Image shared, Image storm, int storm_rows, int storm_columns, Image flakes, Image words, int word_rows, Image average, int average_rows, int average_columns,
    Image shadows, int shadow_rows, int shadow_columns, Image soft, Image cast, Image stretches, Image hs, Image palette, Image n3, int rows, int columns, double light_level, double storm_level
) {
    PIXEL(rows, columns)
    float light = light_level, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows, px = (column + 0.5f) / DENSITY, py = (row + 0.5f) / DENSITY;
    View at = look(stretches, hs, row, column);
    Color tone = load(palette), powder = load(palette + 15), flake = load(palette + 18), air = sample_image(storm, storm_rows, storm_columns, u * storm_columns, v * storm_rows), white = rgb(1, 1, 1);
    float glow = halo(at.x, at.h), spread = expf(-sqrtf(square(at.x - LIGHT_X) + square(at.h - LIGHT_H)) / 520);
    Color scene = pixel(shared, size, index) * air.b + tone * (air.r * light * (0.012f + 0.95f * glow + 0.135f * (float)storm_level * spread)) + powder * (air.g * (0.62f + 1.5f * spread));
    float dust = 1 - expf(-flakes[index]);
    scene = scene * (1 - 0.5f * dust) + (flake * 0.34f + tone * (0.8f * glow * light)) * dust;
    if (word_rows) {
        int shadow_size = shadow_rows * shadow_columns;
        if (row < word_rows) {
            int word_size = word_rows * columns;
            float ta = words[3 * word_size + index], above = sample_plane(shadows, shadow_rows, shadow_columns, px * shadow_columns / W, py * DENSITY / 4);
            Color ambient = sample_image(average, average_rows, average_columns, u * average_columns, v * average_rows);
            float level = (ambient.r + ambient.g + ambient.b) / 3 + 0.010f;
            Color tint = rgb(clamp(ambient.r / level, 0.0f, 2.0f), clamp(ambient.g / level, 0.0f, 2.0f), clamp(ambient.b / level, 0.0f, 2.0f));
            float gx = column > 0 && column < columns - 1 ? soft[index + 1] - soft[index - 1] : 0, gy = row > 0 && row < word_rows - 1 ? soft[index + columns] - soft[index - columns] : 0;
            float ax = px - (CX + LIGHT_X), ay = py - (HORIZON - LIGHT_H), r = sqrtf(ax * ax + ay * ay) + 1, facing = (gx * ax + gy * ay) / r * 2.6f * DENSITY;
            float grain = 0.95f + 0.05f * tanhf(1.5f * sample_noise(n3, px / 610, py / 330));
            Color lettering = pixel(words, word_size, index) * mix(white, tint, 0.14f) * (0.92f * grain * (1 + 0.34f * clamp(facing, -1.0f, 0.0f)));
            lettering = lettering + tone * (saturate(facing) * (0.18f + 0.75f * expf(-r / 330)) * ta * 0.55f * light);
            float shade = 1 - 0.80f * smoothstep(0.0f, 0.30f, above);
            scene = scene * (shade * (1 - ta * 0.97f)) + lettering * 0.97f;
        } else {
            float down = py - FLOOR, reach = FLOOR - 26 - 2.6f * down;
            Color shine = sample_image(cast, shadow_rows, shadow_columns, px * shadow_columns / W, reach * DENSITY / 4);
            scene = scene + shine * (0.085f * smoothstep(2.0f, 26.0f, down) * expf(-down / 85));
        }
    }
    store(output, size, index, scene);
}

extern "C" __global__ void firs(
    float* image, Image table, int count, Image sprites, Image stretches, Image hs, Image palette, Image n1, int rows, int columns,
    double light_level, double storm_level, double lean_level, double phase
) {
    PIXEL(rows, columns)
    View at = look(stretches, hs, row, column);
    if (at.h < -90 || at.h > 640 || fabsf(at.x) < 560) return;
    float light = light_level, blow = storm_level, lean = lean_level, wave = phase;
    Color tone = load(palette), ambient = load(palette + 12), powder = load(palette + 15), c = pixel(image, size, index);
    for (int k = 0; k < count; k++) {
        Image tree = table + 8 * k;
        float up = (at.h - tree[1]) / tree[2];
        if (up < -0.02f || up > 1.08f) continue;
        float rise = powf(saturate(up), 1.7f), f = tree[7];
        float sway = sinf(wave * 1.15f + f) + 0.45f * sinf(wave * 2.7f + 2.1f * f) + 0.25f * sinf(wave * 5.9f + 0.7f * f);
        float bend = (0.27f * lean + (0.006f + 0.040f * lean) * sway) * rise;
        float flutter = (0.0015f + 0.0045f * lean) * sample_noise(n1, at.x / 520 - wave * 0.11f, at.h / 420 + f) * saturate(4 * up);
        float x = (at.x - tree[0] - (bend + flutter) * tree[2]) / tree[3] + 0.5f, y = 1 - up - 0.35f * bend * bend / fmaxf(rise, 0.05f) - 0.5f * flutter;
        if (x < 0 || x > 1 || y < 0 || y > 1) continue;
        int height = (int)tree[5], width = (int)tree[6];
        Image sprite = sprites + (int)tree[4];
        float a = sample_ink(sprite, height, width, x * width, y * height), white = sample_ink(sprite + height * width, height, width, x * width, y * height);
        float far = saturate(1.05f - tree[2] / 560), toward = saturate(0.5f - 0.5f * at.x * (x - 0.5f) / fabsf(at.x) * 2.4f);
        Color needles = ambient * 0.10f + tone * (0.0035f * light), snow = ambient * 1.55f + powder * 0.20f + tone * (light * 0.055f * toward);
        Color body = mix(needles, snow, 0.85f * white * (0.45f + 0.55f * saturate(1.4f * up)));
        float air = saturate(blow * (0.12f + 0.62f * far)) + 0.05f * far, buried = smoothstep(0.075f, -0.005f, up + 0.018f * sample_noise(n1, at.x / 300, f));
        body = body * (1 - air) + (powder * 0.85f + tone * (0.022f * light)) * air;
        body = body * (1 - buried) + c * buried;
        c = c * (1 - a) + body * a;
    }
    store(image, size, index, c);
}

extern "C" __global__ void veil(
    float* image, Image storm, int storm_rows, int storm_columns, Image fine, Image soft, Image large, int large_rows, int large_columns, Image stretches, Image hs, Image palette, int rows, int columns, double light_level
) {
    PIXEL(rows, columns)
    float light = light_level, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows;
    View at = look(stretches, hs, row, column);
    Color tone = load(palette), powder = load(palette + 15), flake = load(palette + 18);
    float glow = halo(at.x, at.h), near = saturate(sample_plane(storm + 3 * storm_rows * storm_columns, storm_rows, storm_columns, u * storm_columns, v * storm_rows));
    float specks = fine[index] + soft[index] + sample_plane(large, large_rows, large_columns, u * large_columns, v * large_rows);
    Color c = pixel(image, size, index) * (1 - near) + (powder * 1.1f + tone * (light * (0.02f + 0.40f * glow))) * near;
    float solid = 1 - expf(-1.1f * specks);
    c = c * (1 - 0.70f * solid) + (flake * 0.52f + tone * (0.8f * glow * light)) * solid;
    store(image, size, index, c);
}
