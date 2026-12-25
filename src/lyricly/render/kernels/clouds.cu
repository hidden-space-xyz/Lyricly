struct Air {
    Image weather, shape, detail;
    float coverage, wind;
};

static __device__ float density(const Air& air, float x, float y, float z, bool fine) {
    float hf = (y - CLOUD_BASE) / (CLOUD_TOP - CLOUD_BASE);
    float profile = smoothstep(0.0f, 0.16f, hf) * smoothstep(1.0f, 0.42f, hf);
    x -= air.wind;
    float coverage = clamp(air.coverage + 0.16f * sample_noise(air.weather, x / 52000, z / 52000), 0.02f, 0.98f);
    if (fine) {
        float q = sample_volume(air.shape, SHAPE_SIZE, x / 4300 + 0.37f, y / 4300 + 0.11f, z / 4300 + 0.7f) - 0.35f;
        x += 1250 * q;
        y += 330 * q;
        z -= 900 * q;
    }
    float b = sample_volume(air.shape, SHAPE_SIZE, x / 15500, y / 6400 + air.wind * 0.000004f, z / 9800) * profile;
    float d = saturate((b - (1 - coverage)) / coverage);
    if (fine) {
        float e = 0.64f * sample_volume(air.detail, DETAIL_SIZE, x / 3100 + air.wind * 0.00002f, y / 1600, z / 2100);
        e += 0.36f * sample_volume(air.detail, DETAIL_SIZE, x / 900 - air.wind * 0.00003f, y / 560, z / 640 + 0.3f);
        float border = 0.80f * (1 - e);
        d = saturate((d - border * (1 - d)) / fmaxf(1 - border * (1 - d), 0.05f));
    }
    return d;
}

extern "C" __global__ void march(float* output, Image weather, Image shape, Image detail, int start, int rows, int columns, double coverage, double wind) {
    PIXEL(rows, columns)
    const int steps = 36;
    const float lengths[3] = {180, 520, 1150}, weights[3] = {180, 340, 630};
    Air air = {weather, shape, detail, (float)coverage, (float)wind};
    float h = (start + row + 0.5f) * GRID_STEP, x = (column + 0.5f) * GRID_STEP - CX - GRID_STEP;
    float ray_length = sqrtf(square(x / FOCAL) + 1);
    float dx = x / FOCAL / ray_length, dy = sinf(h / FOCAL) / ray_length, dz = cosf(h / FOCAL) / ray_length;
    float t0 = CLOUD_BASE / dy, ds = fminf((CLOUD_TOP - CLOUD_BASE) / dy, 9000.0f) / steps;
    float haze = expf(-square(t0 / 34000));
    float seed = sinf(x * 12.9898f + h * 78.233f) * 43758.5453f, random = seed - truncf(seed);
    float transmittance = 1, light = 0, ambient = 0;
    for (int k = 0; k < steps; k++) {
        float s = t0 + ds * (k + 0.25f + 0.5f * random);
        float px = dx * s, py = dy * s, pz = dz * s;
        float d = density(air, px, py, pz, true) * haze;
        if (d <= 0) continue;
        float tau = 0;
        for (int m = 0; m < 3; m++) tau += weights[m] * density(air, px, py + lengths[m] * 0.10f, pz + lengths[m], false);
        float transmit = expf(-d * 0.0064f * ds), weight = transmittance * (1 - transmit);
        light += weight * (expf(-tau * 0.0078f) + 0.20f * expf(-tau * 0.0013f));
        ambient += weight * (0.35f + 0.65f * saturate((py - CLOUD_BASE) / (CLOUD_TOP - CLOUD_BASE)));
        transmittance *= transmit;
    }
    store(output, size, index, rgb(light, ambient, transmittance));
}
