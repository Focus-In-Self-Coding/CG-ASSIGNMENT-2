#version 330 core
in vec3 v_frag_pos;
in vec3 v_normal;
in vec2 v_texcoord;

out vec4 FragColor;

uniform vec3 u_light_pos;
uniform vec3 u_view_pos;
uniform vec3 u_light_color;
uniform vec3 u_color;
uniform sampler2D u_texture;
uniform int u_use_texture;

void main() {
    vec3 base = u_color;
    if (u_use_texture == 1) {
        base *= texture(u_texture, v_texcoord).rgb;
    }

    vec3 N = normalize(v_normal);
    vec3 L = normalize(u_light_pos - v_frag_pos);
    vec3 V = normalize(u_view_pos - v_frag_pos);
    vec3 H = normalize(L + V);

    // Warm sky + cool floor hemisphere ambient for richer 3D shading
    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ambient = mix(vec3(0.18, 0.19, 0.22), vec3(0.32, 0.34, 0.38), hemi);

    // Key diffuse + soft wrap fill
    float diff = max(dot(N, L), 0.0);
    float fill = max(dot(N, normalize(vec3(-L.x, 0.6, -L.z))), 0.0) * 0.18;

    // Blinn-Phong specular + subtle grazing rim highlight
    float spec = pow(max(dot(N, H), 0.0), 36.0) * 0.26;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.12;

    vec3 lit = (ambient + (diff + fill + spec) * u_light_color + vec3(rim)) * base;
    FragColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
}