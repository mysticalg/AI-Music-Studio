#pragma once
#include <algorithm>
#include <array>
#include <cstring>
#include <juce_audio_formats/juce_audio_formats.h>

// Map the first decoded PCM sample to the first playable sample. Restrict
// MP3-specific handling to the JUCE reader that exposes the encoded frames.
// Other backends can already honour a file's gapless metadata.
namespace aims::rebuild
{
struct ImportTiming
{
    int start = 0;
    juce::int64 length = 0;
};

inline ImportTiming importTiming(const juce::File& file, const juce::AudioFormatReader& reader)
{
    ImportTiming range{0, reader.lengthInSamples};
    if (reader.getFormatName() != "MP3 file" || range.length <= 0)
        return range;
    juce::FileInputStream input(file);
    std::array<juce::uint8, 256> h{};
    if (!input.openedOk() || input.read(h.data(), 10) != 10)
        return range;
    juce::int64 offset = 0;
    if (std::memcmp(h.data(), "ID3", 3) == 0)
    {
        if ((h[6] | h[7] | h[8] | h[9]) & 128)
            return range;
        offset = 10 + (h[6] << 21) + (h[7] << 14) + (h[8] << 7) + h[9];
        if (h[3] == 4 && (h[5] & 16) != 0)
            offset += 10;
    }
    // Some taggers leave a zero-filled gap between the declared ID3
    // size and the first MPEG frame. Count the actual frames instead of
    // letting the reader estimate the duration from the file byte size.
    // Only skip a bounded prefix of zeroes, never a damaged audio packet.
    const auto limit = offset + 1024 * 1024;
    for (;;)
    {
        if (!input.setPosition(offset) || input.read(h.data(), (int)h.size()) != (int)h.size())
            return range;
        if (h.front() != 0)
            break;
        offset += std::find_if(h.begin(), h.end(), [](auto byte) { return byte != 0; }) - h.begin();
        if (offset > limit)
            return range;
    }
    const int version = (h[1] >> 3) & 3;
    if (h[0] != 255 || (h[1] & 224) != 224 || version == 1 || ((h[1] >> 1) & 3) != 1)
        return range;
    constexpr int rates[] = {44100, 48000, 32000, 0};
    const int rate = rates[(h[2] >> 2) & 3] / (version == 3 ? 1 : version == 2 ? 2 : 4);
    if (double(rate) != reader.sampleRate || rate == 0)
        return range;
    const bool mono = (h[3] >> 6) == 3;
    const int tag = 4 + (version == 3 ? (mono ? 17 : 32) : (mono ? 9 : 17));
    const auto starts = [&](int i, const char *text) { return std::memcmp(h.data() + i, text, 4) == 0; };
    const auto word = [&](int i) { return juce::ByteOrder::bigEndianInt(h.data() + i); };
    if (!starts(tag, "Xing") && !starts(tag, "Info"))
    {
        // With no frame count, a first-frame bitrate estimate can cut a VBR
        // song in half. Count intact MPEG frames without decoding twice.
        constexpr int high[]{0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0};
        constexpr int low[]{0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0};
        const auto bytes = input.getTotalLength();
        const auto samples = version == 3 ? 1152 : 576;
        if (!input.setPosition(offset))
            return range;
        juce::BufferedInputStream stream(input, 65536);
        juce::int64 count = 0;
        while (offset + 4 <= bytes)
        {
            juce::uint8 frame[4]{};
            if (!stream.setPosition(offset) || stream.read(frame, 4) != 4)
                return range;
            if (std::memcmp(frame, "TAG", 3) == 0 || std::memcmp(frame, "APET", 4) == 0 ||
                std::memcmp(frame, "ID3", 3) == 0)
                break;
            if (frame[0] != h[0] || (frame[1] & 254) != (h[1] & 254) || (frame[2] & 12) != (h[2] & 12))
                return range;
            const auto kbps = (version == 3 ? high : low)[frame[2] >> 4];
            if (kbps == 0)
                return range;
            const auto size = (version == 3 ? 144000 : 72000) * kbps / rate + ((frame[2] >> 1) & 1);
            if (offset + size > bytes)
                break;
            offset += size;
            count += samples;
            if (count > 1800LL * rate)
                break;
        }
        if (count > 0)
            range.length = count;
        return range;
    }
    const auto flags = word(tag + 4);
    if ((flags & 1) == 0 || (flags & ~15u) != 0)
        return range;
    const juce::int64 blocks = word(tag + 8);
    const juce::int64 samples = blocks * (version == 3 ? 1152 : 576);
    if (blocks < 1 || (range.length != blocks * 1152 && range.length != samples))
        return range;
    // MPEG-2 and MPEG-2.5 Layer III carry half as many samples per frame.
    range.length = samples;
    const int encoder = tag + 12 + ((flags & 2) ? 4 : 0) + ((flags & 4) ? 100 : 0) + ((flags & 8) ? 4 : 0);
    if (!starts(encoder, "LAME") && !starts(encoder, "Lavc") && !starts(encoder, "Lavf"))
        return range;
    const int delay = (h[encoder + 21] << 4) | (h[encoder + 22] >> 4);
    const int padding = ((h[encoder + 22] & 15) << 8) | h[encoder + 23];
    // The delay and padding fields include encoder priming only. Decoding
    // shifts 529 samples from the end to the start of the same PCM span.
    if (delay == 4095 || padding == 4095 || padding < 529 || samples <= delay + padding)
        return range;
    return {delay + 529, samples - delay - padding};
}

// Analysis windows overlap. Seeking into an MP3 at every boundary can drop
// a frame or lose the bit reservoir. Retain the overlap and only decode
// consecutive samples, including the first frame containing encoder priming.
inline bool importRead(juce::AudioFormatReader& reader, juce::AudioBuffer<float>& out, juce::int64 begin,
                       int lead, juce::int64 length, juce::AudioBuffer<float>& carry, juce::int64& next,
                       int overlap)
{
    const int left = int(std::max<juce::int64>(0, -begin));
    const auto first = begin + left, end = std::min(length, begin + out.getNumSamples());
    if (first < 0 || first > next || first >= end || next > end || next - first > carry.getNumSamples())
        return false;
    if (next == 0 && lead > 0)
    {
        juce::AudioBuffer<float> discard(2, lead);
        if (!reader.read(&discard, 0, lead, 0, true, true))
            return false;
    }
    const int copied = int(next - first);
    if (copied > 0)
        for (int c = 0; c < 2; ++c)
            out.copyFrom(c, left, carry, c, carry.getNumSamples() - copied, copied);
    const int count = int(end - next);
    if (count > 0 && !reader.read(&out, left + copied, count, next + lead, true, true))
        return false;
    next = end;
    const int keep = std::min(overlap, copied + count);
    carry.setSize(2, keep, false, false, true);
    for (int c = 0; c < 2; ++c)
        carry.copyFrom(c, 0, out, c, left + copied + count - keep, keep);
    return true;
}
} // namespace aims::rebuild
