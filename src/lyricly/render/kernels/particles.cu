extern "C" __global__ void stars(float* canvas, Image catalogue, int count, int rows, int columns, double time, double angle_cosine, double angle_sine) {
    POINT(count)
    Image q = catalogue + 11 * index;
    float t = time, cosine = angle_cosine, sine = angle_sine, ahead = q[2] * cosine + q[1] * sine;
    if (ahead <= 0.12f || q[1] <= -0.02f) return;
    float low = clamp(1.25f - q[1] * 1.6f, 0.45f, 1.2f);
    float beat = 1 + low * (0.38f * sinf(t * (3 + 5 * q[7]) + q[8] * 6.28f) + 0.24f * sinf(t * (9 + 7 * q[9]) + q[10] * 6.28f));
    float power = q[3] * fmaxf(beat, 0.05f), weight[3] = {power * q[4], power * q[5], power * q[6]};
    splat(canvas, rows, columns, q[0] / ahead * FOCAL + CX, WATERLINE - (q[1] * cosine - q[2] * sine) / ahead * FOCAL, weight, 3);
}

extern "C" __global__ void sparks(float* canvas, Image seeds, int count, int rows, int columns, double time, double fire_level, double wind_level) {
    POINT(count)
    const float pi = 3.14159265358979f;
    float c[6], t = time, fire = fire_level, wind = wind_level;
    for (int k = 0; k < 6; k++) c[k] = seeds[k * count + index];
    if (c[1] >= fminf(1.0f, fire * 0.75f)) return;
    float life = 1.7f + 2.6f * c[0], phase = wrap(t / life + c[1]), age = phase * life, a = c[2] * pi;
    bool border = c[5] < 0.6f;
    float x = (border ? CX + cosf(a) * DISC_RADIUS : c[2] * W) + age * (c[3] - 0.5f) * 130 + 26 * sinf(age * 2.4f + c[4] * 6.3f) + age * (22 + 210 * powf(wind, 1.5f));
    float y = (border ? WATERLINE - sinf(a) * DISC_RADIUS : WATERLINE + 5.0f) - age * (60 + 130 * c[4]);
    float weight = sinf(phase * pi) * (0.4f + 2.2f * c[3] * c[3] * c[3]) * (0.65f + 0.35f * sinf(t * 14 + c[1] * 40)) * fminf(1.0f, fire) * 7;
    splat(canvas, rows, columns, x, y, &weight, 1);
}

extern "C" __global__ void motes(float* canvas, Image seeds, int count, int rows, int columns, double time, double wind_level, double camera_angle) {
    POINT(count)
    float c[6], t = time, wind = wind_level, angle = camera_angle;
    for (int k = 0; k < 6; k++) c[k] = seeds[k * count + index];
    float x = wrap((c[0] * 1.2f - 0.1f + t * (0.004f + 0.010f * c[1]) * (0.5f + wind * 2)) / 1.2f) * 1.2f - 0.1f;
    float y = wrap((c[2] * 1.2f - 0.1f + 0.018f * sinf(t * (0.25f + 0.3f * c[3]) + c[4] * 6.3f) - t * 0.0035f * c[1] + angle * FOCAL / H) / 1.2f) * 1.2f - 0.1f;
    float sparkle = fmaxf(0.45f + 0.55f * sinf(t * (0.5f + 0.8f * c[5]) + c[3] * 6.3f), 0.0f) * (0.25f + c[4] * c[4]);
    float weight[2] = {c[1] < 0.6f ? sparkle : 0, c[1] < 0.6f ? 0 : sparkle};
    splat(canvas, rows, columns, x * W / 2, y * H / 2, weight, 2);
}
