#define LIGHTNING rgb(0.78f, 0.88f, 1.06f)
#define ROCK rgb(1.12f, 0.94f, 0.80f)

static __device__ __forceinline__ float halo(float x, float h) {
    float r = sqrtf(square(x - LIGHT_X) + square(h - LIGHT_H));
    return 0.80f * expf(-r / 30) + 0.34f * expf(-r / 95) + 0.13f * expf(-r / 290) + 0.040f * expf(-r / 800);
}

static __device__ __forceinline__ float spread(float x, float h, float cx, float ch, float reach) { return expf(-sqrtf(square(x - cx) + square(h - ch)) / reach); }

struct Spot {
    float x, h;
};

static __device__ __forceinline__ Spot on_field(Image rig, View at) {
    const float eye = 2.1f, slope = 0.030f, end = 62;
    float down = -at.h / FOCAL - slope, k = down > 0.001f ? fminf((eye + slope * rig[8] + rig[7]) / down, end) : end;
    float z = fmaxf(rig[8] + k, 1.0f);
    return {(rig[6] + at.x / FOCAL * k) / z * FOCAL, (rig[7] + at.h / FOCAL * k) / z * FOCAL};
}

extern "C" __global__ void backdrop(
    float* output, Image stars, Image clouds, int sky_rows, Image trail, int has_trail, Image bolt, int bolt_rows, int bolt_columns, double flash_level, double flash_x, double flash_h,
    Image range, int range_rows, Image field, int field_rows, int layer_columns, double left, double top, double field_top, Image plume, int plume_rows, int plume_columns,
    Image rig, Image palette, Image n1, Image n3, int rows, int columns, double time, double light_level, double storm_level, double drift
) {
    PIXEL(rows, columns)
    float t = time, light = light_level, storm = storm_level, d = drift, flash = flash_level;
    View at = look(rig, (column + 0.5f) / DENSITY, (row + 0.5f) / DENSITY);
    float x = at.x, h = at.h, glow = halo(x, h), burst = flash > 0 ? flash * spread(x, h, flash_x, flash_h, 430) : 0.0f;
    Color tone = load(palette), zenith = load(palette + 3), horizon = load(palette + 6), fill = load(palette + 9), ambient = load(palette + 12), powder = load(palette + 15);
    Color image = zenith + horizon * (expf(-fmaxf(h, 0.0f) / 360) + 0.35f * expf(-fmaxf(h, 0.0f) / 1100));
    float su = at.u * DENSITY, sv = at.v * DENSITY;
    if (sv < sky_rows) {
        Color cloud = sample_image(clouds, sky_rows, columns, su, sv);
        float clear = saturate(1 - 1.6f * storm), cloudy = 1 - 0.80f * smoothstep(250.0f, 640.0f, h);
        cloud = rgb(cloud.r * cloudy, cloud.g * cloudy, mix(1.0f, cloud.b, cloudy));
        image = image + sample_image(stars, sky_rows, columns, su, sv) * (smoothstep(60.0f, 420.0f, h) * clear);
        if (has_trail) image = image + sample_image(trail, sky_rows, columns, su, sv) * smoothstep(10.0f, 90.0f, h);
        image = image * mix(1.0f, cloud.b, 0.86f) + tone * (light * cloud.r * (0.07f + 1.5f * glow)) + ambient * (cloud.g * 0.90f);
        image = image + tone * (glow * light * mix(0.72f, 1.0f, cloud.b));
        if (flash > 0) {
            float strike = sample_plane(bolt, bolt_rows, bolt_columns, at.u / W * bolt_columns, at.v / W * bolt_columns);
            image = image + LIGHTNING * (flash * (1.9f * strike + 0.035f) + burst * (0.42f + 0.55f * cloud.g));
        }
    }
    int range_size = range_rows * layer_columns, field_size = field_rows * layer_columns;
    float gx = (x - (float)left) * DENSITY, gy = ((float)top - h) * DENSITY;
    float cover = gy < 0 ? 0.0f : sample_plane(range, range_rows, layer_columns, gx, gy);
    if (cover > 0) {
        float light_of[5];
        for (int k = 0; k < 5; k++) light_of[k] = sample_plane(range + (k + 1) * range_size, range_rows, layer_columns, gx, gy);
        float distance = expf(light_of[3]);
        Color c = tone * (light_of[0] * light * 0.62f) + fill * light_of[1] + ambient * light_of[2];
        if (flash > 0) c = c + LIGHTNING * ((0.30f * light_of[1] + 0.22f * light_of[0] + 0.05f * light_of[2]) * (0.45f * flash + 1.5f * burst));
        c = c * mix(ROCK, rgb(1, 1, 1), smoothstep(0.1f, 0.6f, light_of[4]));
        float air = 1 - expf(-distance * (0.000018f + 0.000030f * storm) * (1 + 1.4f * expf(-fmaxf(h, 0.0f) / 150)));
        c = c * (1 - air) + (horizon * (0.62f + 0.5f * expf(-fmaxf(h, 0.0f) / 200)) + tone * (0.10f * glow * light) + LIGHTNING * (0.10f * burst)) * air;
        image = image * (1 - cover) + c * cover;
        float bank = sample_noise(n1, x / 2300 - d * 0.00006f - t * 0.0016f, h / 620 + t * 0.0008f) + 0.5f * sample_noise(n3, x / 2700 - d * 0.0001f, h / 700);
        float mist = cover * saturate((0.72f + 0.20f * bank) * expf(-powf(fmaxf(h + 40, 0.0f) / (105 + 22 * bank), 1.5f)));
        image = image * (1 - mist) + (horizon * 1.05f + powder * 0.12f + tone * (0.10f * glow * light) + LIGHTNING * (0.08f * flash)) * mist;
    }
    if (h > 0 && h < PLUME_TOP) {
        float a = saturate(sample_plane(plume, plume_rows, plume_columns, (x - (float)left) / PLUME_STEP, (PLUME_TOP - h) / PLUME_STEP));
        image = image * (1 - 0.78f * a) + (tone * (light * (0.030f + 1.05f * glow)) + powder * 0.60f + LIGHTNING * (0.10f * flash + 0.40f * burst)) * a;
    }
    Spot spot = on_field(rig, at);
    float fx = (spot.x - (float)left) * DENSITY, fy = ((float)field_top - spot.h) * DENSITY;
    float near = fy < 0 ? 0.0f : sample_plane(field, field_rows, layer_columns, fx, fy);
    if (near > 0) {
        float key = sample_plane(field + field_size, field_rows, layer_columns, fx, fy), side = sample_plane(field + 2 * field_size, field_rows, layer_columns, fx, fy);
        float sky = sample_plane(field + 3 * field_size, field_rows, layer_columns, fx, fy), z = expf(sample_plane(field + 4 * field_size, field_rows, layer_columns, fx, fy));
        Color c = tone * (key * light * 0.14f) + fill * (side * 0.52f) + ambient * (sky * 1.15f) + LIGHTNING * (flash * (0.10f * side + 0.05f * sky));
        float wx = spot.x / FOCAL * z, slide = d * 0.62f;
        float streak = sample_noise(n1, (wx - slide) / 40 + 0.004f * z, z / 6.5f + 0.35f * sample_noise(n1, (wx - slide) / 120, z / 60)) + 0.6f * sample_noise(n3, (wx - 1.3f * slide) / 26, z / 3.6f);
        float blown = smoothstep(0.0f, 2.2f, streak + 1.9f * storm - 0.60f) * saturate(1.7f * storm) * mix(0.50f, 1.0f, smoothstep(5.0f, 22.0f, z)) * 0.92f;
        c = c * (1 - blown) + (powder * (1.05f + 0.22f * streak) + tone * (0.018f * light) + LIGHTNING * (0.10f * flash)) * blown;
        image = image * (1 - near) + c * near;
    }
    store(output, size, index, image);
}

static __device__ __forceinline__ void cubic(float u, float* w) {
    float v = 1 - u;
    w[0] = -0.5f * u * v * v;
    w[1] = 1 + u * u * (1.5f * u - 2.5f);
    w[2] = 1 + v * v * (1.5f * v - 2.5f);
    w[3] = -0.5f * v * u * u;
}

static __device__ void sample_words(Image words, int rows, int columns, float x, float y, float* total) {
    x -= 0.5f;
    y -= 0.5f;
    for (int c = 0; c < 4; c++) total[c] = 0;
    if (!(x > -2 && y > -2 && x < columns + 1 && y < rows + 1)) return;
    int i = (int)floorf(x), j = (int)floorf(y);
    float across[4], down[4];
    cubic(x - i, across);
    cubic(y - j, down);
    for (int q = 0; q < 4; q++) {
        int line = j + q - 1;
        if (line < 0 || line >= rows) continue;
        for (int p = 0; p < 4; p++) {
            int place = i + p - 1;
            if (place < 0 || place >= columns) continue;
            for (int c = 0; c < 4; c++) total[c] += across[p] * down[q] * words[(c * rows + line) * columns + place];
        }
    }
    for (int c = 0; c < 4; c++) total[c] = fmaxf(total[c], 0.0f);
    total[3] = fminf(total[3], 1.0f);
}

extern "C" __global__ void blend(
    float* output, Image shared, Image storm, int storm_rows, int storm_columns, Image flakes, Image words, int word_rows, Image average, int average_rows, int average_columns,
    Image shadows, int shadow_rows, int shadow_columns, Image soft, Image cast, Image rig, Image palette, Image n3, int rows, int columns,
    double light_level, double storm_level, double flash_level, double flash_x, double flash_h
) {
    PIXEL(rows, columns)
    float light = light_level, flash = flash_level, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows, px = (column + 0.5f) / DENSITY, py = (row + 0.5f) / DENSITY;
    View at = look(rig, px, py);
    Color tone = load(palette), powder = load(palette + 15), flake = load(palette + 18), air = sample_image(storm, storm_rows, storm_columns, u * storm_columns, v * storm_rows), white = rgb(1, 1, 1);
    float glow = halo(at.x, at.h), wide = spread(at.x, at.h, LIGHT_X, LIGHT_H, 520), burst = flash > 0 ? flash * spread(at.x, at.h, flash_x, flash_h, 560) : 0.0f;
    Color scene = pixel(shared, size, index) * air.b + tone * (air.r * light * (0.010f + 0.80f * glow + 0.050f * (float)storm_level * wide)) + powder * (air.g * (0.72f + 0.9f * wide));
    scene = scene + LIGHTNING * (air.g * (0.038f * flash + 0.32f * burst));
    float dust = 1 - expf(-flakes[index]), ink = 0;
    scene = scene * (1 - 0.5f * dust) + (flake * (0.30f + 0.28f * flash) + tone * (0.7f * glow * light)) * dust;
    if (word_rows) {
        int shadow_size = shadow_rows * shadow_columns;
        float dx = (px - CX) / rig[9], dy = (py - PIVOT) / rig[9], wx = CX + dx * rig[10] + dy * rig[11] + rig[12], wy = PIVOT + dy * rig[10] - dx * rig[11] + rig[13];
        if (wy > FLOOR) {
            float down = wy - FLOOR, reach = FLOOR - 26 - 2.6f * down;
            Color shine = sample_image(cast, shadow_rows, shadow_columns, wx * shadow_columns / W, reach * DENSITY / 4);
            scene = scene + shine * (0.085f * smoothstep(2.0f, 26.0f, down) * expf(-down / 85));
        }
        if (wy < WORDS_END) {
            float letter[4], above = sample_plane(shadows, shadow_rows, shadow_columns, wx * shadow_columns / W, wy * DENSITY / 4), sx = wx * DENSITY, sy = wy * DENSITY;
            sample_words(words, word_rows, columns, sx, sy, letter);
            ink = letter[3];
            Color ambient = sample_image(average, average_rows, average_columns, u * average_columns, v * average_rows);
            float level = (ambient.r + ambient.g + ambient.b) / 3 + 0.010f;
            Color tint = rgb(clamp(ambient.r / level, 0.0f, 2.0f), clamp(ambient.g / level, 0.0f, 2.0f), clamp(ambient.b / level, 0.0f, 2.0f));
            float gx = sample_plane(soft, word_rows, columns, sx + 1, sy) - sample_plane(soft, word_rows, columns, sx - 1, sy), gy = sample_plane(soft, word_rows, columns, sx, sy + 1) - sample_plane(soft, word_rows, columns, sx, sy - 1);
            float ax = wx - (CX + LIGHT_X), ay = wy - (HORIZON - LIGHT_H), r = sqrtf(ax * ax + ay * ay) + 1, facing = (gx * ax + gy * ay) / r * 2.6f * DENSITY;
            float grain = 0.95f + 0.05f * tanhf(1.5f * sample_noise(n3, wx / 610, wy / 330));
            Color lettering = rgb(letter[0], letter[1], letter[2]) * mix(white, tint, 0.14f) * (1.02f * grain * (1 + 0.34f * clamp(facing, -1.0f, 0.0f)));
            lettering = lettering + (tone * light + LIGHTNING * (0.8f * flash)) * (saturate(facing) * (0.18f + 0.75f * expf(-r / 330)) * ink * 0.50f);
            float shade = 1 - (0.80f - 0.25f * fminf(flash, 1.0f)) * smoothstep(0.0f, 0.30f, above) * smoothstep(WORDS_END, FLOOR + 10.0f, wy);
            scene = scene * (shade * (1 - ink * 0.97f)) + lettering * 0.97f;
        }
    }
    store(output, size, index, scene);
    output[3 * size + index] = ink;
}

extern "C" __global__ void firs(
    float* image, Image table, int count, Image sprites, Image rig, Image palette, Image n1, int rows, int columns, double light_level, double storm_level, double lean_level, double phase, double flash_level
) {
    PIXEL(rows, columns)
    View at = look(rig, (column + 0.5f) / DENSITY, (row + 0.5f) / DENSITY);
    if (at.h < -140 || at.h > 720 || fabsf(at.x) < 480) return;
    float light = light_level, blow = storm_level, lean = lean_level, wave = phase, flash = flash_level;
    Color tone = load(palette), fill = load(palette + 9), ambient = load(palette + 12), powder = load(palette + 15), c = pixel(image, size, index);
    for (int k = 0; k < count; k++) {
        Image tree = table + 9 * k;
        float depth = tree[8], closer = depth / (depth - rig[8]);
        float foot_x = (tree[0] - rig[6] / depth * FOCAL) * closer, foot_h = (tree[1] - rig[7] / depth * FOCAL) * closer, tall = tree[2] * closer, broad = tree[3] * closer;
        float up = (at.h - foot_h) / tall;
        if (up < -0.02f || up > 1.08f) continue;
        float rise = powf(saturate(up), 1.7f), f = tree[7];
        float sway = sinf(wave * 1.15f + f) + 0.45f * sinf(wave * 2.7f + 2.1f * f) + 0.25f * sinf(wave * 5.9f + 0.7f * f);
        float bend = (0.27f * lean + (0.006f + 0.045f * lean) * sway) * rise;
        float flutter = (0.0015f + 0.0045f * lean) * sample_noise(n1, at.x / 520 - wave * 0.11f, at.h / 420 + f) * saturate(4 * up);
        float x = (at.x - foot_x - (bend + flutter) * tall) / broad + 0.5f, y = 1 - up - 0.35f * bend * bend / fmaxf(rise, 0.05f) - 0.5f * flutter;
        if (x < 0 || x > 1 || y < 0 || y > 1) continue;
        int height = (int)tree[5], width = (int)tree[6];
        Image sprite = sprites + (int)tree[4];
        float a = sample_ink(sprite, height, width, x * width, y * height), white = sample_ink(sprite + height * width, height, width, x * width, y * height);
        float far = saturate(1.05f - tree[2] / 560), toward = saturate(0.5f - 0.5f * at.x * (x - 0.5f) / fabsf(at.x) * 2.4f);
        Color needles = ambient * rgb(0.16f, 0.21f, 0.15f) + tone * (0.0030f * light) + LIGHTNING * (0.004f * flash);
        Color snow = ambient * 0.95f + fill * 0.26f + tone * (light * 0.050f * toward) + LIGHTNING * (0.07f * flash);
        Color body = mix(needles, snow, 0.85f * white * (0.45f + 0.55f * saturate(1.4f * up)));
        float air = saturate(blow * (0.10f + 0.55f * far)) + 0.05f * far, buried = smoothstep(0.075f, -0.005f, up + 0.018f * sample_noise(n1, at.x / 300, f));
        body = body * (1 - air) + (powder * 0.80f + tone * (0.016f * light) + LIGHTNING * (0.05f * flash)) * air;
        body = body * (1 - buried) + c * buried;
        c = c * (1 - a) + body * a;
    }
    store(image, size, index, c);
}

extern "C" __global__ void veil(
    float* image, Image storm, int storm_rows, int storm_columns, Image fine, Image soft, Image large, int large_rows, int large_columns, Image rig, Image palette, int rows, int columns,
    double light_level, double flash_level, double flash_x, double flash_h
) {
    PIXEL(rows, columns)
    float light = light_level, flash = flash_level, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows;
    View at = look(rig, (column + 0.5f) / DENSITY, (row + 0.5f) / DENSITY);
    Color tone = load(palette), powder = load(palette + 15), flake = load(palette + 18);
    float glow = halo(at.x, at.h), near = saturate(sample_plane(storm + 3 * storm_rows * storm_columns, storm_rows, storm_columns, u * storm_columns, v * storm_rows));
    float burst = flash > 0 ? flash * spread(at.x, at.h, flash_x, flash_h, 600) : 0.0f;
    float specks = fine[index] + soft[index] + sample_plane(large, large_rows, large_columns, u * large_columns, v * large_rows);
    Color c = pixel(image, size, index) * (1 - near) + (powder * 1.15f + tone * (light * (0.012f + 0.32f * glow)) + LIGHTNING * (0.05f * flash + 0.20f * burst)) * near;
    float solid = 1 - expf(-1.1f * specks);
    c = c * (1 - 0.70f * solid) + (flake * (0.46f + 0.34f * flash) + tone * (0.7f * glow * light)) * solid;
    store(image, size, index, c);
}
