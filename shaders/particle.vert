#version 450
//-------------------------------------------------------------------------------------//
// PART J: PARTICLE VERTEX SHADER
//-------------------------------------------------------------------------------------//
// Your inputs should match the vertex attributes you established with your particle
// pipeline in PART E, locations included. You must transform your particles from
// world-space to clip-space like any other vertex. You MUST define gl_PointSize if you
// want your shader to run, since we are using points. Divide point_scale by w to achieve
// perspective-correct sizing (see how lightpoint.vert does it).


layout(location = 0) out flat vec3 out_pos; 

layout(push_constant) uniform Push {
    mat4 vp;
    float point_scale;
    float time;
    float radiusX;
    float radiusZ;
} pc;

layout(location = 0) in vec3 in_position;

void main()
{
    // Edited for per-particle phase variation, based on the tutorial provided
    vec3 pos = in_position;

    pos.x += cos((pc.time + in_position.z)*0.25) * pc.radiusX;
    pos.z += sin((pc.time + in_position.x)*0.25) * pc.radiusZ;


    gl_Position = pc.vp * vec4(pos, 1.0);
    // changed to implement attribute curves
    // the particles start tiny and get bigger as they get closer to the ground
    float normalized = clamp((1/max(pos.y, 0.1)), 0, 3);
    gl_PointSize = (pc.point_scale / gl_Position.w) * (normalized);
    out_pos = pos;
}