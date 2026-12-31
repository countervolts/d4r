// What an RTX card's texture unit does otherwise than AMD's, measured on one: for the shaders that have to give its pictures.
#ifndef RTX_TEXTURE_HLSLI
#define RTX_TEXTURE_HLSLI
// A filtered read cuts the coordinate down to 21 binary places and takes the nearest 1 / 256 of a texel of that; AMD's cuts nothing.
// Of an image of 16-bit floats it returns binary16: such an image is a Texture2D<float16_t4> wherever a shader filters it
float2 place21(float2 uv) { return floor(uv * 2097152.0) * (1.0 / 2097152.0); }
// A write into an 8-bit image cuts the value to 12 binary places, or to 11 where the image has a sign, and takes the nearest code of
// that, of a tie the smaller one. AMD's write takes the nearest code: the factor breaks the ties, and nothing else is that near to one
#define UNORM8(v) (floor((v) * 4096.0) * (0.99999904632568359375 / 4096.0))
#define SNORM8(v) (trunc((v) * 2048.0) * (0.99999904632568359375 / 2048.0))
// The codes by themselves: 0 ... 255, and 0 ... 1023 of a write of v * scale into 10 bits, which cuts to 14 places
#define CODE8(v) floor(mad(floor((v) * 4096.0), 255.0 / 4096.0, 2047.0 / 4096.0))
#define CODE10(v, scale) floor(mad(floor((v) * ((scale) * 16384.0)), 1023.0 / 16384.0, 8191.0 / 16384.0))
// A write into a game's picture, whose format only the runtime knows (its outputCodes): LAST is 255 or 1023, the last code of 8 or 10
// bits, and AMD's write keeps the code that this gives. 0: a picture of floats, which both cards' writes cut
float3 outputCode(float3 v, float last)
{
    [branch] if (last > 0.0)
    {
        const float places = 16.0 * last + 16.0, unit = 1.0 / places;
        v = floor(mad(floor(v * places), last * unit, 0.5 - unit)) / last;
    }
    return v;
}
#endif
