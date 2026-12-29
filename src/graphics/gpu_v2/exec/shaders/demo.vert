#version 450
// One triangle that covers the lower-left `extent` part of clip space; 1.0 covers the whole target.
layout(push_constant) uniform Push {
	float extent;
	uint color_index;
	float tex_weight;
	uint pad;
} pc;
layout(location = 0) out vec2 uv;
void main() {
	vec2 corner = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
	uv = corner;
	gl_Position = vec4(corner * 2.0 * pc.extent - 1.0, 0.0, 1.0);
}
