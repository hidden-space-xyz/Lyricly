#define LOOSE_VALUES 16
#define FAR_AWAY 3600.0f
#define DISC 19.0f

static __device__ __forceinline__ float astray(Image rig, View at, float* across, float* above) {
    float cosine = cosf(rig[5]), sine = sinf(rig[5]), ahead = FOCAL * cosine + LIGHT_H * sine;
    *across = at.u - CX - LIGHT_X / ahead * FOCAL;
    *above = HORIZON - at.v - (LIGHT_H * cosine - FOCAL * sine) / ahead * FOCAL;
    return sqrtf(square(*across) + square(*above));
}

static __device__ __forceinline__ float halo(float r) {
    return 0.62f * expf(-r / 34) + 0.26f * expf(-r / 105) + 0.115f * expf(-r / 330) + 0.040f * expf(-r / 900);
}

struct Weather {
    float time, light, storm, drift;
};

struct Air {
    Color tone, zenith, horizon, fill, ambient, powder;
};

static __device__ float travel(Image map, Image crests, Image n1, Vec eye, Vec d, const Weather& w, float jitter, float limit, float* thick) {
    float k = 0.9f, before = k, flat = sqrtf(d.x * d.x + 1), ray = sqrtf(d.x * d.x + d.y * d.y + 1), reach = 0.09f + 0.55f * w.storm, was = 30, last = 0;
    bool dusty = w.storm > 0.03f;
    *thick = 0;
    for (int i = 0; i < 280 && k < limit; i++) {
        float x = eye.x + d.x * k, y = eye.y + d.y * k, z = eye.z + k, gap = y - ground(map, x, z);
        if (gap < 0) {
            for (int j = 0; j < 9; j++) {
                float m = 0.5f * (before + k);
                if (eye.y + d.y * m > ground(map, eye.x + d.x * m, eye.z + m)) before = m;
                else k = m;
            }
            return k;
        }
        before = k;
        float closing = 0.74f * flat - d.y, step = closing > 0.02f ? gap / closing : 0.2f * k + gap;
        if (closing <= 0 && gap > 12) return limit;
        step = clamp(step, 0.0009f * k + 0.004f, 0.16f * k + 0.4f);
        if (i == 0) step *= 0.4f + 0.6f * jitter;
        if (dusty && k < 260) {
            float over = clamp((y - read_map(crests, MAP_ROWS / 2, MAP_COLUMNS / 2, x, z)) / (reach * (1 + 0.012f * k)), 0.0f, 30.0f), change = over - was;
            float near = fabsf(change) > 0.01f ? (expf(-was) - expf(-over)) / change : expf(-over);
            was = over;
            if (near > 0.002f) {
                float slide = 1.15f * w.drift, wisp = sample_noise(n1, (x - slide) / 31 + 0.003f * z, z / 7.5f + 0.35f * y) + 0.7f * sample_noise(n1, (x - 1.35f * slide) / 13 + 0.4f, z / 3.1f + 0.8f * y);
                *thick += near * powf(smoothstep(-0.9f + 0.5f * (1 - w.storm), 2.1f, wisp), 1.5f) * last * ray;
            }
        }
        step = fminf(step, limit - k + 0.001f);
        k += step;
        last = step;
    }
    return limit;
}

static __device__ bool touch(Image piece, Vec o, Vec d, float* k, Vec* normal, Vec* at) {
    Vec p = o + vec(piece[0], piece[1], piece[2]) * -1.0f;
    float from[3], to[3], enter = -1e9f, leave = 1e9f, sign = 1;
    int face = 0;
    for (int j = 0; j < 3; j++) {
        Image axis = piece + 3 + 3 * j;
        from[j] = dot(p, vec(axis[0], axis[1], axis[2]));
        to[j] = dot(d, vec(axis[0], axis[1], axis[2]));
        float inverse = 1 / (fabsf(to[j]) < 1e-6f ? 1e-6f : to[j]), t0 = (-piece[12 + j] - from[j]) * inverse, t1 = (piece[12 + j] - from[j]) * inverse;
        if (fminf(t0, t1) > enter) {
            enter = fminf(t0, t1);
            face = j;
            sign = to[j] > 0 ? -1 : 1;
        }
        leave = fminf(leave, fmaxf(t0, t1));
    }
    if (enter > leave || leave < 0 || enter < 0) return false;
    Image axis = piece + 3 + 3 * face;
    *k = enter;
    *normal = vec(axis[0], axis[1], axis[2]) * sign;
    *at = vec(from[0] + to[0] * enter, from[1] + to[1] * enter, from[2] + to[2] * enter);
    return true;
}

static __device__ float loose_shade(Image loose, int count, Vec o, Vec d) {
    float k;
    Vec n, at;
    for (int j = 0; j < count; j++)
        if (touch(loose + LOOSE_VALUES * j, o, d, &k, &n, &at)) return 0.25f;
    return 1;
}

static __device__ Color paint_wood(Image n1, Image n3, float tone, float along, float across, float kind, float seed) {
    float grain = sample_noise(n3, along / 5.2f + 0.37f * kind + seed, across * 1.55f + 0.13f * kind), vein = sample_noise(n3, along / 1.7f + seed, across * 5.5f + 0.2f);
    float split = smoothstep(1.3f, 2.3f, sample_noise(n1, along / 2.6f + 0.21f * kind, across * 9.0f + seed)), patch = sample_noise(n1, along / 9 + seed, across / 3 + 0.5f);
    Color old = mix(rgb(0.150f, 0.128f, 0.110f), rgb(0.255f, 0.232f, 0.208f), saturate(0.45f + 0.30f * patch)), fresh = mix(rgb(0.400f, 0.262f, 0.142f), rgb(0.560f, 0.392f, 0.230f), saturate(0.5f + 0.25f * patch));
    float worn = 1 - tone, level = 1 + (0.10f + 0.10f * worn) * grain + 0.07f * vein - 0.62f * split * (0.25f + 0.75f * worn);
    if (kind == 7) return rgb(0.115f, 0.098f, 0.080f);
    return mix(old, fresh, tone) * clamp(level, 0.12f, 1.6f);
}

static __device__ Color shade_wood(Image map, Image hull, Image planks, Image ship, Image n1, Image n3, const Air& air, const Weather& w, Vec p, Vec n, Vec q, Vec m, Wood wood, float depth) {
    const Vec fill = unit(vec(-0.42f, 0.46f, -0.78f));
    Vec to = moon();
    float facing = dot(n, to), key = 0;
    if (facing > 0) {
        key = facing * ship_shade(hull, planks, ship, q + m * 0.035f, aboard(ship, to), 0.02f);
        float flat = sqrtf(to.x * to.x + to.z * to.z);
        for (float s = 0.4f; s < 60 && key > 0; s *= 1.28f) key *= smoothstep(-0.06f * s, 0.06f * s, p.y + to.y / flat * s - ground(map, p.x + to.x / flat * s, p.z + to.z / flat * s));
    }
    float open = 1, sum = 0;
    for (int k = 1; k <= 4; k++) {
        float s = 0.13f * k * k;
        sum += saturate(timber(hull, planks, ship, q + m * s).gap / s) * (1.0f / k);
    }
    open = mix(0.10f, 1.0f, saturate(sum / 2.0833f));
    float over = p.y - ground(map, p.x, p.z), low = saturate(over / 0.9f);
    Color albedo = paint_wood(n1, n3, wood.tone, wood.along, wood.across, wood.kind, 0.0f);
    float dust = smoothstep(0.50f, 0.86f, n.y + 0.10f * sample_noise(n1, p.x / 3, p.z / 3)) * 0.80f * (wood.kind == 7 ? 0.0f : 1.0f) + 0.55f * (1 - smoothstep(0.0f, 0.35f, over + 0.08f * sample_noise(n3, p.x / 4, p.z / 4)));
    albedo = mix(albedo, rgb(0.52f, 0.41f, 0.30f), saturate(dust));
    Color c = air.tone * (key * w.light * 1.15f) + air.fill * (1.65f * open * (0.18f + 0.82f * fmaxf(0.0f, dot(n, fill)))) + air.ambient * (2.1f * open * (0.55f + 0.45f * n.y));
    c = c + (air.tone * (0.050f * w.light) + air.fill * 0.32f) * rgb(1.0f, 0.80f, 0.62f) * (open * saturate(0.5f - 0.5f * n.y) * (0.45f + 0.55f * (1 - low)));
    return albedo * c;
}

static __device__ Color shade_sand(
    Image map, Image lights, int light_rows, int light_columns, Image ripples, Image hull, Image planks, Image ship, Image loose, int loose_count, Image n1, Image n3, const Air& air, const Weather& w, Vec p, Vec view, float depth
) {
    const Vec fill = unit(vec(-0.55f, 0.50f, -0.67f));
    Vec to = moon();
    float width = p.z + SHIFT, pixel = depth / (FOCAL * DENSITY), ex = fmaxf(0.0016f * width, pixel), ez = fmaxf(0.0045f * width, pixel);
    float gx = (smooth_ground(map, p.x + ex, p.z) - smooth_ground(map, p.x - ex, p.z)) / (2 * ex), gz = (smooth_ground(map, p.x, p.z + ez) - smooth_ground(map, p.x, p.z - ez)) / (2 * ez);
    float steep = smoothstep(0.40f, 0.55f, sqrtf(gx * gx + gz * gz)), creep = 0.10f * w.drift;
    float bend = 0.35f * sample_noise(n1, p.x / 37, p.z / 37), strength = (1 - steep) * saturate(0.75f + 0.35f * sample_noise(n1, p.x / 60 + 0.3f, p.z / 45));
    float sizes[2] = {21.8f, 128.0f}, heights[2] = {0.0046f, 0.022f}, waves[2] = {0.17f, 1.0f};
    for (int k = 0; k < 2; k++) {
        float shown = strength * smoothstep(0.42f, 0.13f, pixel / waves[k]);
        if (shown <= 0) continue;
        float e = 0.12f * waves[k], u = (p.x + bend * waves[k] * 6 - creep * (k ? 0.35f : 1.0f)) / sizes[k], v = p.z / sizes[k], h = e / sizes[k];
        gx += shown * heights[k] * (sample_noise(ripples, u + h, v) - sample_noise(ripples, u - h, v)) / (2 * e);
        gz += shown * heights[k] * (sample_noise(ripples, u, v + h) - sample_noise(ripples, u, v - h)) / (2 * e);
    }
    Vec n = unit(vec(-gx, 1, -gz));
    float facing = fmaxf(0.0f, dot(n, to)), key = powf(facing, 0.88f) * read_map(lights, light_rows, light_columns, p.x, p.z), open = read_map(lights + light_rows * light_columns, light_rows, light_columns, p.x, p.z);
    if (fabsf(p.x - ship[0]) < 32 && p.z < ship[2] + 9 && p.z > 0) {
        Vec q = board(ship, p + vec(0, 0.03f, 0));
        if (key > 0.004f) key *= ship_shade(hull, planks, ship, q, aboard(ship, to), 0.018f);
        if (key > 0.004f && loose_count) key *= loose_shade(loose, loose_count, p, to);
        Vec up = aboard(ship, vec(0, 1, 0));
        if (fabsf(q.x) < 17 && fabsf(q.y) < 6) {
            float shut = 0;
            for (int k = 1; k <= 3; k++) shut += (1 - saturate(timber(hull, planks, ship, q + up * (0.32f * k)).gap / (0.32f * k))) / 3;
            open *= 1 - 0.72f * shut;
        }
    }
    float speck = sample_noise(n3, p.x / 2.3f, p.z / 2.3f) * smoothstep(0.020f, 0.004f, pixel), stain = sample_noise(n1, p.x / 26 + 0.15f, p.z / 60);
    Color albedo = mix(rgb(0.52f, 0.425f, 0.340f), rgb(0.42f, 0.330f, 0.252f), saturate(0.35f + 0.22f * stain)) * (1 + 0.07f * speck);
    Vec half = unit(to + view * -1.0f);
    float shine = powf(saturate(dot(n, half)), 26.0f) * key;
    Color c = albedo * (air.tone * (key * w.light * 0.64f) + air.fill * (0.36f * open * fmaxf(0.0f, dot(n, fill))) + air.ambient * (1.05f * open * (0.5f + 0.5f * n.y)));
    c = c + air.tone * (0.055f * shine * w.light);
    if (pixel < 0.012f && key > 0.02f) {
        float cell = 0.035f;
        int i = (int)floorf(p.x / cell), j = (int)floorf(p.z / cell);
        float luck = chance(i, j, 61), beat = 0.5f + 0.5f * sinf(w.time * (0.7f + chance(i, j, 62)) + 6.28f * chance(i, j, 63));
        if (luck > 0.9965f) c = c + air.tone * (1.3f * key * w.light * beat * smoothstep(0.012f, 0.004f, pixel));
    }
    float slide = 0.95f * w.drift, streak = sample_noise(n1, (p.x - slide) / 34 + 0.004f * p.z, p.z / 5.2f + 0.35f * sample_noise(n1, (p.x - slide) / 90, p.z / 48)) + 0.65f * sample_noise(n3, (p.x - 1.35f * slide) / 24, p.z / 2.7f);
    float blown = smoothstep(0.0f, 2.3f, streak + 1.7f * w.storm - 1.05f) * saturate(2.4f * w.storm) * mix(0.45f, 0.85f, smoothstep(4.0f, 18.0f, depth));
    return mix(c, air.powder * (0.95f + 0.20f * streak) + air.tone * (0.05f * w.light * (0.3f + 0.7f * key)), blown);
}

extern "C" __global__ void backdrop(
    float* output, Image stars, Image clouds, int sky_rows, Image trail, int has_trail, Image map, Image crests, Image lights, int light_rows, int light_columns, Image ripples,
    Image hull, Image planks, Image ship, Image loose, int loose_count, Image rig, Image palette, Image n1, Image n3, int rows, int columns, int samples, double time, double light_level, double storm_level, double drift
) {
    PIXEL(rows, columns)
    Weather w = {(float)time, (float)light_level, (float)storm_level, (float)drift};
    Air air = {load(palette), load(palette + 3), load(palette + 6), load(palette + 9), load(palette + 12), load(palette + 15)};
    View at = look(rig, (column + 0.5f) / DENSITY, (row + 0.5f) / DENSITY);
    float h = at.h, mx, my, r = astray(rig, at, &mx, &my), glow = halo(r);
    Color sky = air.zenith + air.horizon * (expf(-fmaxf(h, 0.0f) / 330) + 0.30f * expf(-fmaxf(h, 0.0f) / 1100));
    float su = at.u * DENSITY, sv = at.v * DENSITY;
    if (sv < sky_rows) {
        Color cloud = sample_image(clouds, sky_rows, columns, su, sv);
        float cloudy = (1 - 0.80f * smoothstep(300.0f, 680.0f, h)) * smoothstep(20.0f, 230.0f, h) * (1 - 0.45f * saturate(w.storm)), clear = saturate(1 - 1.25f * w.storm);
        cloud = rgb(cloud.r * cloudy, cloud.g * cloudy, mix(1.0f, cloud.b, cloudy));
        sky = sky + sample_image(stars, sky_rows, columns, su, sv) * (smoothstep(30.0f, 380.0f, h) * clear * smoothstep(DISC, DISC + 60.0f, r));
        if (has_trail) sky = sky + sample_image(trail, sky_rows, columns, su, sv) * smoothstep(10.0f, 90.0f, h);
        sky = sky * mix(1.0f, cloud.b, 0.86f) + air.tone * (w.light * cloud.r * (0.05f + 1.25f * glow)) + air.ambient * (cloud.g * 0.80f);
        float seas = smoothstep(-0.7f, 1.0f, sample_noise(n1, 0.31f + mx / DISC * 0.10f, 0.62f + my / DISC * 0.10f)), rough = sample_noise(n3, 0.2f + mx / DISC * 0.05f, 0.4f + my / DISC * 0.05f);
        float disc = smoothstep(DISC + 0.9f, DISC - 0.9f, r) * (1 - 0.55f * seas + 0.06f * rough) * (0.80f + 0.20f * sqrtf(saturate(1 - square(r / DISC))));
        sky = sky + air.tone * ((glow * 0.62f * mix(0.60f, 1.0f, cloud.b) + 1.25f * disc * mix(0.12f, 1.0f, cloud.b)) * w.light);
    }
    Vec eye = vec(rig[6], EYE + rig[7], rig[8]), eye_aboard = board(ship, eye);
    float seed = sinf(column * 12.9898f + row * 78.233f) * 43758.5453f, jitter = seed - truncf(seed), nearest = FAR_AWAY;
    Color total = rgb(0, 0, 0);
    for (int k = 0; k < samples; k++) {
        float right = 0.25f + 0.5f * (k & 1), down = samples == 4 ? 0.25f + 0.5f * (k >> 1) : right;
        View to = look(rig, (column + right) / DENSITY, (row + down) / DENSITY);
        Vec d = vec(to.x / FOCAL, to.h / FOCAL, 1), straight = unit(d);
        float ray = sqrtf(dot(d, d)), thick = 0, reach;
        Color c = sky;
        bool wooden = false;
        Vec direction = aboard(ship, straight), found = vec(0, 0, 0);
        float s = 0.3f, far = 90;
        Wood wood;
        if (enclose(eye_aboard, direction, &s, &far)) {
            for (int j = 0; j < 130 && s < far; j++) {
                wood = timber(hull, planks, ship, eye_aboard + direction * s);
                if (wood.d < 0.0025f + 0.00022f * s) {
                    wooden = true;
                    break;
                }
                s += fmaxf(0.72f * wood.d, 0.004f);
            }
        }
        float barrier = wooden ? s / ray : FAR_AWAY, hit;
        Image flying = 0;
        Vec side, spot, n, mark;
        for (int j = 0; j < loose_count; j++) {
            if (!touch(loose + LOOSE_VALUES * j, eye, d, &hit, &n, &mark) || hit > barrier) continue;
            barrier = hit;
            flying = loose + LOOSE_VALUES * j;
            side = n;
            spot = mark;
            wooden = true;
        }
        reach = d.y > 0.62f ? barrier : travel(map, crests, n1, eye, d, w, fabsf(jitter), barrier, &thick);
        bool solid = reach < FAR_AWAY;
        wooden = wooden && reach >= barrier;
        if (wooden && flying) {
            float key = fmaxf(0.0f, dot(side, moon()));
            Color albedo = paint_wood(n1, n3, flying[15], spot.x, spot.y + spot.z, 1, 0.3f);
            c = albedo * (air.tone * (key * w.light * 1.15f) + air.fill * (1.5f * (0.25f + 0.75f * fmaxf(0.0f, dot(side, unit(vec(-0.42f, 0.46f, -0.78f)))))) + air.ambient * 1.9f);
        } else if (wooden) {
            float e = 0.006f + 0.0004f * s;
            Vec q = eye_aboard + direction * s, m = vec(0, 0, 0);
            const float signs[4][3] = {{1, -1, -1}, {-1, -1, 1}, {-1, 1, -1}, {1, 1, 1}};
            for (int j = 0; j < 4; j++) {
                Vec v = vec(signs[j][0], signs[j][1], signs[j][2]);
                m = m + v * timber(hull, planks, ship, q + v * e).d;
            }
            m = unit(m);
            if (dot(m, direction) > 0) m = unit(m + direction * (-1.02f * dot(m, direction)));
            c = shade_wood(map, hull, planks, ship, n1, n3, air, w, eye + straight * s, unit(ashore(ship, m)), q, m, wood, reach);
        }
        if (solid && !wooden) c = shade_sand(map, lights, light_rows, light_columns, ripples, hull, planks, ship, loose, loose_count, n1, n3, air, w, eye + d * reach, straight, reach);
        if (!solid && d.y < 0) {
            solid = true;
            c = air.horizon;
        }
        if (solid) {
            float haze = 1 - expf(-reach * ray * (0.00030f + 0.00075f * w.storm) * (1 + 0.8f * expf(-fmaxf(to.h, 0.0f) / 90)));
            c = mix(c, air.horizon * 1.02f + air.tone * (0.50f * glow * w.light), haze);
        }
        float veil = 1 - expf(-thick * (0.030f + 0.30f * w.storm * w.storm));
        c = c * (1 - veil) + (air.powder * 0.92f + air.tone * (w.light * (0.018f + 0.75f * glow))) * veil;
        total = total + c;
        nearest = fminf(nearest, reach);
    }
    store(output, size, index, total * (1.0f / samples));
    output[3 * size + index] = nearest;
}

extern "C" __global__ void blend(
    float* output, Image shared, Image storm, int storm_rows, int storm_columns, Image grains, Image words, int word_rows, Image average, int average_rows, int average_columns,
    Image shadows, int shadow_rows, int shadow_columns, Image soft, Image cast, Image rig, Image palette, Image n3, int rows, int columns, double light_level, double storm_level
) {
    PIXEL(rows, columns)
    float light = light_level, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows, px = (column + 0.5f) / DENSITY, py = (row + 0.5f) / DENSITY;
    View at = look(rig, px, py);
    Color tone = load(palette), powder = load(palette + 15), grain = load(palette + 18), air = sample_image(storm, storm_rows, storm_columns, u * storm_columns, v * storm_rows), white = rgb(1, 1, 1);
    float mx, my, r = astray(rig, at, &mx, &my), glow = halo(r), wide = expf(-r / 560);
    Color scene = pixel(shared, size, index) * air.b + tone * (air.r * light * (0.012f + 0.85f * glow + 0.060f * (float)storm_level * wide)) + powder * (air.g * (0.66f + 0.75f * wide));
    float dust = 1 - expf(-grains[index]), ink = 0;
    scene = scene * (1 - 0.35f * dust) + (grain * 0.20f + tone * (0.8f * glow * light + 0.10f * wide)) * dust;
    if (word_rows) {
        float dx = (px - CX) / rig[9], dy = (py - PIVOT) / rig[9], wx = CX + dx * rig[10] + dy * rig[11] + rig[12], wy = PIVOT + dy * rig[10] - dx * rig[11] + rig[13];
        if (wy > FLOOR) {
            float down = wy - FLOOR;
            Color shine = sample_image(cast, shadow_rows, shadow_columns, wx * shadow_columns / W, (FLOOR - 20 - 2.2f * down) * DENSITY / 4);
            scene = scene + shine * (0.055f * smoothstep(20.0f, 80.0f, down) * expf(-down / 130));
        }
        if (wy < WORDS_END) {
            float letter[4], above = sample_plane(shadows, shadow_rows, shadow_columns, wx * shadow_columns / W, wy * DENSITY / 4), sx = wx * DENSITY, sy = wy * DENSITY;
            sample_words(words, word_rows, columns, sx, sy, letter);
            ink = letter[3];
            Color ambient = sample_image(average, average_rows, average_columns, u * average_columns, v * average_rows);
            float level = (ambient.r + ambient.g + ambient.b) / 3 + 0.010f;
            Color tint = rgb(clamp(ambient.r / level, 0.0f, 2.0f), clamp(ambient.g / level, 0.0f, 2.0f), clamp(ambient.b / level, 0.0f, 2.0f));
            float gx = sample_plane(soft, word_rows, columns, sx + 1, sy) - sample_plane(soft, word_rows, columns, sx - 1, sy), gy = sample_plane(soft, word_rows, columns, sx, sy + 1) - sample_plane(soft, word_rows, columns, sx, sy - 1);
            float ax = wx - (CX + LIGHT_X), ay = wy - (HORIZON - LIGHT_H), far = sqrtf(ax * ax + ay * ay) + 1, facing = (gx * ax + gy * ay) / far * 2.6f * DENSITY;
            float rough = 0.95f + 0.05f * tanhf(1.5f * sample_noise(n3, wx / 610, wy / 330));
            Color lettering = rgb(letter[0], letter[1], letter[2]) * mix(white, tint, 0.14f) * (1.02f * rough * (1 + 0.34f * clamp(facing, -1.0f, 0.0f)));
            lettering = lettering + tone * (light * saturate(facing) * (0.16f + 0.70f * expf(-far / 420)) * ink * 0.50f);
            float shade = 1 - 0.80f * smoothstep(0.0f, 0.30f, above) * smoothstep(WORDS_END, FLOOR + 10.0f, wy);
            scene = scene * (shade * (1 - ink * 0.97f)) + lettering * 0.97f;
        }
    }
    store(output, size, index, scene);
    output[3 * size + index] = ink;
}

extern "C" __global__ void veil(float* image, Image storm, int storm_rows, int storm_columns, Image fine, Image soft, Image rig, Image palette, int rows, int columns, double light_level) {
    PIXEL(rows, columns)
    float light = light_level, u = (column + 0.5f) / columns, v = (row + 0.5f) / rows;
    View at = look(rig, (column + 0.5f) / DENSITY, (row + 0.5f) / DENSITY);
    Color tone = load(palette), powder = load(palette + 15), grain = load(palette + 18);
    float mx, my, glow = halo(astray(rig, at, &mx, &my)), near = saturate(sample_plane(storm + 3 * storm_rows * storm_columns, storm_rows, storm_columns, u * storm_columns, v * storm_rows));
    Color c = pixel(image, size, index) * (1 - near) + (powder * 1.05f + tone * (light * (0.012f + 0.32f * glow))) * near;
    float solid = 1 - expf(-(fine[index] + soft[index]));
    store(image, size, index, c * (1 - 0.45f * solid) + (grain * 0.26f + tone * (0.7f * glow * light)) * solid);
}
