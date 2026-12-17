#pragma once
namespace aims::rebuild
{
// A Library value is an installation-specific slot. Resolve the catalogue
// content ID on this machine before writing any value into a new project.
// The same validation and contiguous ordering as the VEC reader is required.
class PadMap
{
    struct Entry
    {
        const char *name;
        int key, original;
        const char *digest;
    };
    static constexpr Entry entries[] = {
        {"Bassdrum C Library", 36, 190, "058db4b8f72658afd39100168c3991fadf9e754a032f667cb6b1d37d894bb8c3"},
        {"Bassdrum C Library", 36, 2993, "a8db118024fd479d6d54bc425cd90aa023b596a4aa1321b6bf3c726426abfa12"},
        {"Bassdrum C# Library", 37, 693, "ea12e99966e6ca6a2de7b1b2a9e40d4482d05f3d94392504ad9e698cc1ff9bdf"},
        {"Clap E Library", 40, 1476, "87a5902659d74429b86487f2bfab9bb4bbe058c474d912438d92a82c08f14a00"},
        {"Clap E Library", 40, 857, "3c8ba24df891f3c963d31cec16d9077d2aade0f33aa06751ff5eac1f3b14c1c1"},
        {"Closed HH Library", 42, 12, "cfa5a5f30590a0cc6daaa7d5f8e29e24d2fea0d6061ace0ac51ad525d750b2fa"},
        {"Closed HH Library", 42, 162, "e2589ac58251bd995b5364d11fd16f343460946492cc8b4e143c82267b4538d1"},
        {"Closed HH Library", 42, 902, "c99dcddf8002707029f057f459290ea2cf3568fc7e41625402777ddaa5171467"},
        {"Crash Library", 45, 125, "dfbf2ab03ccd8fbfe35e9c0a6470076ac0bec77de6a52d0c92c912ea5f1e352e"},
        {"Crash Library", 45, 50, "23d09db5892632bd70c1cda7d4e67b7d96f518165c7f85299a7887d791bf35eb"},
        {"Open HH Library", 43, 18, "c59094047073182b688bba9f1dc36685789ef6fab35f60a6e6cdbec17683a6a6"},
        {"Open HH Library", 43, 700, "16373678c02364dd942d402d36c92a236983e4643ce89ba4c0a25e7affb4a96b"},
        {"Open HH Library", 43, 9, "5937b63ac2f688f3e778dae3d904671c7120ffb19d01839342df26723cfb5990"},
        {"Perc Library", 47, 145, "8fc6b5b9c8e31c34ed6e9d4cf8aebdc1d6155288b08ed93da2bed0b5fc3173c7"},
        {"Rev Crash Library", 46, 45, "a825435ef380389a6e449a1848c942f95067d4015ad10e4e1ec60b0dbd1b9c8b"},
        {"Ride Library", 44, 189, "c18c3fe74fd35d0b635b66abf08212b53750d145bcd40c3dca409cbde1bd2c16"},
        {"Snare D Library", 38, 1063, "ca7ea18b00693f3fd0abb443eb55b1e3b07317ec7d508d2225b4271830e0caa3"},
        {"Snare D Library", 38, 1219, "2167abbe93921c65756446ff6f3c7a120460123a9b94cb5f3563649b53eca7a7"},
        {"Snare D Library", 38, 22, "30dd03261d730079a3a958a94a58910e33512bb62ea002df1fd92858bf45f6fb"},
        {"Snare D Library", 38, 742, "ab52bf5f870e0d32f3c9154995a487db5f8482015c78438810fa0badb7e8b12a"},
        {"Snare D# Library", 39, 18, "818720a23bd57645714f59dd1b3e231e2e0c2524bd2607b2ec621cb9eb28976e"},
        {"Snare D# Library", 39, 374, "0dfb749914f2fe54c8b245894b000995178d9995ebf3416dac062bf584e536d0"},
    };
    std::array<int, std::size(entries)> slots{};

  public:
    PadMap()
    {
        auto configured = juce::SystemStats::getEnvironmentVariable("MUTAGEN_PAD_LIBRARY", {});
        auto local = juce::SystemStats::getEnvironmentVariable("LOCALAPPDATA", {});
        auto appData = juce::File::isAbsolutePath(local)
                           ? juce::File(local)
                           : juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
        auto root = juce::File::isAbsolutePath(configured)
                        ? juce::File(configured)
                        : appData.getChildFile("Mutagen Music Studio/Pad Library");
        auto index = root.getChildFile("index.tsv");
        if (index.getSize() <= 0 || index.getSize() > 32 * 1024 * 1024)
            return;
        juce::MemoryBlock bytes;
        if (!index.loadFileAsData(bytes))
            return;
        juce::MemoryInputStream stream(bytes, false);
        std::array<int, 23> order{};
        while (!stream.isExhausted())
        {
            auto row = juce::StringArray::fromTokens(stream.readNextLine(), "\t", "");
            if (row.size() != 5 || !row[0].containsOnly("0123456789") || !row[1].containsOnly("0123456789") ||
                row[0].length() != 2 || row[1].length() > 4 || row[2].length() != 64 ||
                !row[2].containsOnly("0123456789abcdef") || row[3].isEmpty() || row[4].isEmpty() ||
                row[3].length() > 120 || row[4].length() > 120)
                continue;
            const int key = row[0].getIntValue(), slot = row[1].getIntValue();
            if (key < 36 || key > 58 || slot > 4095 || slot != order[size_t(key - 36)] + 1)
                continue;
            ++order[size_t(key - 36)];
            for (size_t j = 0; j < std::size(entries); ++j)
                if (key == entries[j].key && row[2] == entries[j].digest &&
                    root.getChildFile("Audio").getChildFile(row[2] + ".wav").existsAsFile())
                    slots[j] = slot;
        }
    }
    void resolve(var &values, Estimate &result) const
    {
        auto *object = values.getDynamicObject();
        if (!object)
            return;
        // Read once, so a remapped slot cannot be mistaken for a second recipe.
        auto copy = object->getProperties();
        for (int i = 0; i < copy.size(); ++i)
        {
            String name = copy.getName(i).toString();
            if (!name.endsWith(" Library"))
                continue;
            int original = int(std::round(double(copy.getValueAt(i)) * 40.95));
            if (!original)
                continue;
            int slot = 0;
            for (size_t j = 0; j < std::size(entries); ++j)
                if (entries[j].original == original && name == entries[j].name)
                {
                    slot = slots[j];
                    break;
                }
            object->setProperty(name, 100. * slot / 4095.);
            if (!slot)
                ++result.kitFallbacks;
        }
    }
};
} // namespace aims::rebuild
