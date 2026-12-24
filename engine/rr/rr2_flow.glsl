// RR2_FLOW: ../flow64.glsl on the arena, for the including stage
#define FLOW_WORD(i) PRM(FLOW_ARG + i)   // (after NGX's arguments: compile_rr2.py)
#define FLOW_W int(PRM(0))
#define FLOW_H int(PRM(1))
layout(set = 0, binding = 2, std430) coherent buffer FlowFlags { uint w[]; } flow_;
#define FLOW_FLAG(i) flow_.w[i]
#include "../flow64.glsl"
