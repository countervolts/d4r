// layer_dot2.comp, layer_dot2_split.comp: the layer's weight offsets (extract_k.py; halves). Per head h: PO_H4 Q, PO_H5 K, PO_H6 V,
// PO_H7 the attention table, PO_H8 the output projection; per MLP chunk c: PO_C44 W1, PO_C45 its bias, PO_C46 W2; PO_F(i) slot i.
// K_CONST_OFFS (compile_k.py --rdna2): compiled in, the heads' and the chunks' offsets being arithmetic progressions, so
// the shader neither loads the parameter block for them nor waits for it.
#ifdef K_CONST_OFFS
#define PO_H4(e) (K_H4 + (e) * K_HS)
#define PO_H5(e) (K_H5 + (e) * K_HS)
#define PO_H6(e) (K_H6 + (e) * K_HS)
#define PO_H7(e) (K_H7 + (e) * K_HS)
#define PO_H8(e) (K_H8 + (e) * K_HS)
#define PO_C44(e) (K_C44 + (e) * K_C44S)
#define PO_C45(e) (K_C45 + (e) * K_C45S)
#define PO_C46(e) (K_C46 + (e) * K_C46S)
#define PO_F(i) K_F##i
#define K_F46 K_C46
#define PO_QKV(m, h) ((m == 0u ? K_H6 : m == 1u ? K_H4 : K_H5) + (h) * K_HS)
#else
#define PO_H4(e) p.o[4u + 5u * (e)]
#define PO_H5(e) p.o[5u + 5u * (e)]
#define PO_H6(e) p.o[6u + 5u * (e)]
#define PO_H7(e) p.o[7u + 5u * (e)]
#define PO_H8(e) p.o[8u + 5u * (e)]
#define PO_C44(e) p.o[44u + 3u * (e)]
#define PO_C45(e) p.o[45u + 3u * (e)]
#define PO_C46(e) p.o[46u + 3u * (e)]
#define PO_F(i) p.o[i]
#define PO_QKV(m, h) p.o[(m == 0u ? 6u : m == 1u ? 4u : 5u) + 5u * h]
#endif
