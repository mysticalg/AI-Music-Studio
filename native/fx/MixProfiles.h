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
struct Motion {
 const char *key,*label;
 float hz,depth,colour,spread,mix;
 int circuit=0;
};
inline constexpr Motion choruses[]={
 {"astral","Astral Chorus",.17f,.38f,.46f,.88f,.19f},
 {"galaxy","Dancing Galaxy Chorus",.31f,.44f,.48f,.81f,.16f},
 {"thriller","Thriller Chorus",.64f,.26f,.59f,.95f,.25f},
 {"firestarter","Firestarter Chorus",.24f,.21f,.32f,.65f,.115f},
 {"juno-i","Roland JUNO-60 I",.513f,.82f,.5f,1.f,.48f,1},
 {"juno-ii","Roland JUNO-60 II",.863f,.82f,.5f,1.f,.48f,1},
 {"ce-2","BOSS CE-2",.74f,.51f,.43f,.14f,.46f,2},
 {"symphonic","Yamaha SPX90 II Symphonic",.70f,.50f,.61f,.92f,.43f,3}
};
inline constexpr Motion flangers[]={
 {"bf-2","BOSS BF-2",.165f,.96f,.5f,.86f,.47f,1},
 {"spx-a","Yamaha SPX90 II Flange A",2.5f,.50f,.44f,.35f,.50f,2},
 {"spx-b","Yamaha SPX90 II Flange B",.5f,.90f,.36f,.40f,.50f,2}
};
inline constexpr Motion phasers[]={
 {"phase-45","MXR Phase 45",.48f,.74f,.56f,.05f,.47f,1},
 {"phase-90","MXR Phase 90",.285f,.97f,.375f,.36f,.50f,2},
 {"ph-2","BOSS PH-2",.155f,.88f,.57f,.73f,.47f,3}
};
struct Space {
 const char *key,*label;
 float size,damp,spread,mix;
 int circuit=0;
};
inline constexpr Space spaces[]={
 {"astral","Astral Reverb",.58f,.39f,.84f,.16f},
 {"galaxy","Dancing Galaxy Reverb",.43f,.42f,.76f,.078f},
 {"thriller","Thriller Plate",.49f,.24f,.96f,.145f},
 {"firestarter","Firestarter Room",.22f,.63f,.58f,.073f},
 {"emt-140","EMT 140 Plate",.37f,.26f,.90f,.21f,1},
 {"lex-224","Lexicon 224 Hall B",.55f,.34f,.95f,.235f,2},
 {"spx-room","Yamaha SPX90 Room",.28f,.30f,.79f,.175f,3},
 {"spx-vocal","Yamaha SPX90 Vocal",.442f,.50f,.80f,.20f,4}
};
inline constexpr int chorusCircuits=3,flangerCircuits=2,phaserCircuits=3,roomCircuits=4;
inline constexpr float decaySeconds(float size){return .5f+(size-.1f)*(5.f/.9f);}
inline constexpr int predelayMs[]={0,0,32,20,45};
// Attack/release are in ms, threshold and makeup in dB. All model indices
// are persistent. The original processor is always zero.
struct Dynamics {
 const char *key,*label;
 int model;
 float threshold,ratio,attack,release,makeup,mix;
};
inline constexpr Dynamics dynamics[]={
 {"1176","UA 1176 FET",1,-17,4,.39f,95,2.0f,.87f},
 {"la-2a","Teletronix LA-2A",2,-21,3,10,60,2.5f,.90f},
 {"670","Fairchild 670",3,-17,5,.20f,300,1.7f,.88f},
 {"160a","dbx 160A",4,-19,4,12,96,2.1f,.86f},
 {"ssl-g","SSL G Bus",5,-16,2,30,100,1.25f,1.f},
 {"ds1","Weiss DS1-MK3",6,-14,2.3f,2.5f,75,.85f,1.f},
 {"pro-c","FabFilter Pro-C 2 Clean",7,-20,2.5f,12,155,1.6f,1.f},
 {"l2","Waves L2 Adaptive",8,-7,20,.10f,48,0,1.f},
 {"api-2500","API 2500 Medium",9,-17,3,3,100,1.75f,.94f},
 {"2254","Neve 2254/E",10,-18,3,5,400,2.1f,.86f},
 {"el8","EL8 Distressor Dist 3",11,-18,6,4.5f,82,3.1f,.77f},
 {"finalizer","TC Finalizer 96K",12,-15,2.2f,7,145,1.35f,1.f}
};

// Reference renders of the built-in models at 44.1 kHz. Step timings are
// measured in ms at a common 4:1 ratio and -22 dB threshold. Crest changes
// are dB at the factory settings, relative to the dry snare and bass.
struct DynamicsResponse
{
    double attack63, short50, long50, long90, snareCrest, bassCrest;
};
inline constexpr DynamicsResponse measuredDynamics[] = {
    {.39, 98.71, 229.91, 458.46, 3.50, -1.42},   {12.49, 63.92, 75.42, 942.59, 4.18, 2.57},
    {.18, 209.37, 209.37, 692.20, 1.94, -1.46},  {7.12, 47.94, 47.94, 86.28, 3.86, 2.06},
    {27.98, 106.92, 238.75, 474.81, 2.10, 1.26}, {2.47, 339.09, 360.61, 964.15, 3.74, -1.01},
    {14.92, 120.63, 120.63, 370.09, 3.96, 3.15}, {.09, 94.26, 159.57, 400.48, 1.19, -2.26},
    {5.28, 103.95, 104.01, 264.97, 4.11, .96},   {6.55, 290.43, 290.45, 934.24, 4.10, .44},
    {5.08, 69.57, 80.27, 243.49, 3.77, .91},     {2.06, 80.88, 80.88, 250.93, 2.24, .70}};
} // namespace mutagenFX
