#define STARLIGHT rgb(0.78f, 0.92f, 1.22f)
#define TITLE_INK rgb(0.80f, 0.68f, 0.50f)
#define SKYLIGHT rgb(0.34f, 0.52f, 0.86f)

static __device__ __forceinline__ float dissolve(Image n3, float x, float y, float width) {
    return 0.60f * saturate(x / width + 0.5f) + 0.40f * saturate(0.5f + 0.25f * sample_noise(n3, x / 620, y / 620));
}

extern "C" __global__ void letters(
    float* output, Image ink, int ink_rows, int ink_columns, Image n1, Image n3, int rows, int columns, double time, double turn, double left, double top, double width,
    double first, double last, double pace, double leaving, double gleam
) {
    PIXEL(rows, columns)
    float lens = atanf((HORIZON - (row + 0.5f) / DENSITY) / FOCAL), level = lens - (float)turn, t = time, front = leaving;
    float x = ((column + 0.5f) / DENSITY - CX) * cosf(lens) / cosf(level), y = FOCAL * tanf(level);
    float a = fabsf(level) < 1.4f ? sample_ink(ink, ink_rows, ink_columns, (x - (float)left) * DENSITY, ((float)top - y) * DENSITY) : 0;
    Color c = rgb(0, 0, 0);
    if (a > 0) {
        float grain = 0.70f * saturate(0.5f + 0.28f * sample_noise(n3, x / 300, y / 300 + 0.4f));
        float settled = ((t - mix(first, last, saturate(x / (float)width + 0.5f))) / (float)pace - 1.0f) / 1.1f, edge = dissolve(n3, x, y, width);
        float fresh = expf(-square(fmaxf(settled - grain, 0.0f) / 0.75f));
        float band = (x - 0.35f * y) / (float)width + 0.5f - (float)gleam;
        float light = 0.92f + 0.09f * sample_noise(n1, x / 700 + t * 0.05f, y / 500) + 1.5f * expf(-square(band * (float)width / 80));
        Color body = mix(TITLE_INK, SKYLIGHT, 0.75f * smoothstep(0.35f, 1.0f, ((float)top - y) * DENSITY / ink_rows));
        c = mix(body, STARLIGHT * 1.5f, 0.85f * fresh) * light + STARLIGHT * (front > -0.05f ? 0.7f * expf(-square((edge - front) / 0.035f)) : 0.0f);
        c = c * (a * smoothstep(grain, grain + 0.30f, settled) * smoothstep(front - 0.012f, front + 0.012f, edge));
    }
    store(output, size, index, c);
}

extern "C" __global__ void dust(
    float* canvas, Image grains, Image n1, Image n3, int count, int rows, int columns, double time, double turn, double width, double carry, double pace, double leaving, double share
) {
    POINT(count)
    float c[9], t = time;
    for (int k = 0; k < 9; k++) c[k] = grains[k * count + index];
    float age = t - c[4], fall = (0.95f + 0.95f * c[5]) * (float)pace, k = fminf(age / fall, 1.0f);
    bool stray = c[8] < 0.22f;
    if (age <= 0 || (stray && k >= 1)) return;
    float e = k * k * (3 - 2 * k), drift = 4 * k * (1 - k);
    float x = mix(c[2], c[0], e) + (float)carry * (90 + 150 * c[6]) * 6.75f * k * square(1 - k) + 42 * drift * sample_noise(n1, c[2] / 900 + 0.30f * k, c[3] / 900 + 0.08f * c[6]);
    float y = mix(c[3], c[1], e) + 30 * drift * sample_noise(n1, c[2] / 900 + 0.5f, c[3] / 900 - 0.30f * k + 0.08f * c[5]);
    float twinkle = 1 + 0.42f * sinf(t * (4 + 6 * c[5]) + c[6] * 6.28f) + 0.22f * sinf(t * (10 + 7 * c[7]) + c[8] * 6.28f);
    float light = (0.35f + 3.2f * powf(c[7], 7.0f)) * twinkle * smoothstep(0.0f, 0.15f, age) * mix(1.0f, 0.35f, smoothstep(fall, fall + 0.9f * (float)pace, age));
    Color tint = mix(STARLIGHT, TITLE_INK, e);
    if (stray) {
        x += 260 * e * (c[5] - 0.5f);
        y -= 110 * e * c[6];
        light *= powf(1 - k, 1.2f);
        tint = STARLIGHT;
    } else if (leaving > -0.05) {
        float away = (float)leaving - dissolve(n3, c[0], c[1], width);
        if (away >= 1) return;
        if (away > 0) {
            x += powf(away, 1.35f) * (130 + 230 * c[5] + 50 * sample_noise(n1, c[0] / 340 + 0.5f * away, c[1] / 340));
            y += powf(away, 1.5f) * (22 + 85 * c[6]) + 46 * away * sample_noise(n1, c[0] / 340 + 0.37f, c[1] / 340 - 0.5f * away);
            light = powf(1 - away, 1.4f) * (float)share * (0.55f + 0.9f * c[6]) * mix(1.0f, twinkle, away);
            tint = mix(TITLE_INK, STARLIGHT, smoothstep(0.0f, 0.5f, away));
        }
    }
    float level = atanf(y / FOCAL), lens = level + (float)turn, weight[3] = {light * tint.r, light * tint.g, light * tint.b};
    if (fabsf(lens) < 1.4f) splat(canvas, rows, columns, CX + x * cosf(level) / cosf(lens), HORIZON - FOCAL * tanf(lens), weight, 3);
}
