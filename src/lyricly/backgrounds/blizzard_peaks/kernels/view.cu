struct View {
    float u, v, x, h;
};

static __device__ __forceinline__ float elevation(float v, float angle, float* stretch) {
    float lens = atanf((HORIZON - v) / FOCAL), b = fminf(lens + angle, 1.48f);
    *stretch = cosf(lens) / cosf(b);
    return FOCAL * tanf(b);
}

static __device__ __forceinline__ View look(Image rig, float px, float py) {
    float dx = (px - CX) / rig[0], dy = (py - PIVOT) / rig[0], stretch;
    View at;
    at.u = CX + dx * rig[1] + dy * rig[2] + rig[3];
    at.v = PIVOT + dy * rig[1] - dx * rig[2] + rig[4];
    at.h = elevation(at.v, rig[5], &stretch);
    at.x = (at.u - CX) * stretch;
    return at;
}

static __device__ __forceinline__ void project(Image rig, float* point) {
    float dx = point[0] - CX - rig[3], dy = point[1] - PIVOT - rig[4];
    point[0] = CX + (dx * rig[1] - dy * rig[2]) * rig[0];
    point[1] = PIVOT + (dy * rig[1] + dx * rig[2]) * rig[0];
}
