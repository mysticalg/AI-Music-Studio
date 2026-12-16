#pragma once

// Plain units shared by the offline matcher and the insert preset menus.
// These are mix-inspired starting points, not claims about the original sessions.
namespace mutagenFX
{
struct Delay {
 const char *key, *label;
 float leftMs,rightMs,leftRegen,rightRegen,leftHz,rightHz,mix;
 bool stagger;
};
inline constexpr Delay delays[] = {
 {"astral","Astral Delay",320,640,.55f,.49f,6800,5500,.38f,true},
 {"galaxy","Dancing Galaxy Delay",332,657,.43f,.39f,7400,6600,.42f,true},
 {"thriller","Thriller Delay",53,140,.12f,.16f,6900,5100,.13f,false},
 {"firestarter","Firestarter Delay",49,55,.065f,.08f,4100,3700,.105f,false},
 {"roland","Roland RE-201 inspired",167,241,.43f,.39f,3700,2850,.28f,false},
 {"korg","Korg SDD-3000 inspired",375,500,.46f,.42f,8000,4000,.27f,false}
};
struct Chorus {
 const char *key,*label;
 float hz,depth,colour,spread,mix;
};
inline constexpr Chorus choruses[]={
 {"astral","Astral Chorus",.17f,.38f,.46f,.88f,.19f},
 {"galaxy","Dancing Galaxy Chorus",.31f,.44f,.48f,.81f,.16f},
 {"thriller","Thriller Chorus",.64f,.26f,.59f,.95f,.25f},
 {"firestarter","Firestarter Chorus",.24f,.21f,.32f,.65f,.115f}
};
struct Space {
 const char *key,*label;
 float size,damp,spread,mix;
};
inline constexpr Space spaces[]={
 {"astral","Astral Reverb",.58f,.39f,.84f,.16f},
 {"galaxy","Dancing Galaxy Reverb",.43f,.42f,.76f,.078f},
 {"thriller","Thriller Plate",.49f,.24f,.96f,.145f},
 {"firestarter","Firestarter Room",.22f,.63f,.58f,.073f}
};
} // namespace mutagenFX
