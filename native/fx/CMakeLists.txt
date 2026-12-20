cmake_minimum_required(VERSION 3.22)
project(MutagenEffects VERSION 0.4.15 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory("${JUCE_DIR}" JUCE)

# Reuse the console artwork and the same insert implementation across the
# products. JUCE generates separate client code for each VST3 class ID.
set(STUDIO_PANEL "${CMAKE_CURRENT_SOURCE_DIR}/../../plugins/AdvancedVSTi/Source")
juce_add_binary_data(StudioSurface SOURCES "${STUDIO_PANEL}/Hardware.png")
add_library(StudioEffectCore STATIC StudioEffect.cpp)
target_include_directories(StudioEffectCore SYSTEM PUBLIC
    "${JUCE_DIR}/modules/juce_audio_processors_headless/format_types/VST3_SDK")
# Each VST3 must own the JUCE singletons compiled into the static core.
# In particular, a process-wide FFT registry would keep pointers into other
# insert modules after they are unloaded during a song change.
set_target_properties(StudioEffectCore StudioSurface PROPERTIES
    C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
target_compile_options(StudioEffectCore PRIVATE
    "$<$<AND:$<PLATFORM_ID:Linux>,$<COMPILE_LANG_AND_ID:CXX,GNU>>:-fno-gnu-unique>")
target_link_libraries(StudioEffectCore PRIVATE StudioSurface juce::juce_audio_processors juce::juce_dsp
                     PUBLIC juce::juce_recommended_config_flags)
target_compile_definitions(StudioEffectCore PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0 JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1 JUCE_STANDALONE_APPLICATION=0)
target_include_directories(StudioEffectCore PRIVATE "${STUDIO_PANEL}" PUBLIC "${JUCE_DIR}/modules")
add_custom_target(StudioEffects ALL)
add_executable(MutagenEQChecks EXCLUDE_FROM_ALL ParametricEQTests.cpp)
target_link_libraries(MutagenEQChecks PRIVATE StudioEffectCore)
add_executable(MutagenDelayChecks EXCLUDE_FROM_ALL DelayTests.cpp GrooveTests.cpp)
target_link_libraries(MutagenDelayChecks PRIVATE StudioEffectCore)
add_executable(MutagenVisualChecks EXCLUDE_FROM_ALL VisualiserTests.cpp)
target_link_libraries(MutagenVisualChecks PRIVATE StudioEffectCore)
# JUCE 8.0.15 registers only the icon as a dependency of the Windows
# resource. Reuse of a Visual Studio build tree after a version bump would
# otherwise leave Explorer and the installer reporting the previous version.
function(mutagen_resource_version target)
    if(NOT WIN32 OR NOT TARGET ${target}_rc_lib)
        return()
    endif()
    get_target_property(mutagen_code_dir ${target} JUCE_GENERATED_SOURCES_DIRECTORY)
    get_target_property(mutagen_info_file ${target} JUCE_INFO_FILE)
    add_custom_command(
        OUTPUT "${mutagen_code_dir}/${target}_resources.rc"
        APPEND DEPENDS "${mutagen_info_file}"
    )
endfunction()

function(add_ai_music_fx_vst3 target_name product_name plugin_code flavor_code bundle_id)
    juce_add_plugin(${target_name}
        COMPANY_NAME "AI Music Studio" BUNDLE_ID "${bundle_id}"
        IS_SYNTH FALSE NEEDS_MIDI_INPUT FALSE NEEDS_MIDI_OUTPUT FALSE IS_MIDI_EFFECT FALSE
        VST3_CATEGORIES Fx PLUGIN_MANUFACTURER_CODE AIms PLUGIN_CODE ${plugin_code}
        COPY_PLUGIN_AFTER_BUILD FALSE FORMATS VST3 PRODUCT_NAME "${product_name}")
    target_sources(${target_name} PRIVATE PluginEntry.cpp)
    target_compile_definitions(${target_name} PRIVATE STUDIO_EFFECT_ID=${flavor_code})
    mutagen_resource_version(${target_name})
    target_link_libraries(${target_name} PRIVATE StudioEffectCore)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_link_options(${target_name}_VST3 PRIVATE
            "LINKER:--exclude-libs,libStudioEffectCore.a:libStudioSurface.a")
    endif()
    add_dependencies(StudioEffects ${target_name}_VST3)
endfunction()

# Keep the original AI Music Studio VST3 class IDs so saved racks reopen.
add_ai_music_fx_vst3(AIDelay "AI Delay" ADly 100 com.aimusicstudio.aidelay)
add_ai_music_fx_vst3(AIReverb "AI Reverb" ARvb 101 com.aimusicstudio.aireverb)
add_ai_music_fx_vst3(AIChorus "AI Chorus" ACho 102 com.aimusicstudio.aichorus)
add_ai_music_fx_vst3(AIFlanger "AI Flanger" AFlg 103 com.aimusicstudio.aiflanger)
add_ai_music_fx_vst3(AIPhaser "AI Phaser" APhs 104 com.aimusicstudio.aiphaser)
add_ai_music_fx_vst3(AIOverdrive "AI Overdrive" AOvd 105 com.aimusicstudio.aioverdrive)
add_ai_music_fx_vst3(AIDistortion "AI Distortion" ADst 106 com.aimusicstudio.aidistortion)
add_ai_music_fx_vst3(AICompressor "AI Compressor" ACmp 107 com.aimusicstudio.aicompressor)
add_ai_music_fx_vst3(AIAmpEmulator "AI Amp Emulator" AAmp 108 com.aimusicstudio.aiampemulator)
add_ai_music_fx_vst3(AIBitCrusher "AI Bit Crusher" ABtc 109 com.aimusicstudio.aibitcrusher)
add_ai_music_fx_vst3(AIRhythmGate "AI Rhythm Gate" ARgt 110 com.aimusicstudio.airhythmgate)
add_ai_music_fx_vst3(AIGraphicEQ "AI Graphic EQ" AGEq 111 com.aimusicstudio.aigraphiceq)
add_ai_music_fx_vst3(AIParametricEQ "AI Parametric EQ" APEq 112 com.aimusicstudio.aiparametriceq)

add_ai_music_fx_vst3(AIGatedRoom "AI Gated Room" AGRm 113 com.aimusicstudio.aigatedroom)
# Link only the required JUCE objects from the existing static module.
juce_add_binary_data(GuitarRecitals HEADER_NAME MutagenRecitals.h NAMESPACE MutagenRecitals
                     SOURCES "${STUDIO_PANEL}/Recitals/AICleanGuitar/Recital.mtg")
add_library(SessionVoices STATIC SessionVoices.cpp)
set_target_properties(SessionVoices PROPERTIES
    C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
target_compile_options(SessionVoices PRIVATE
    "$<$<AND:$<PLATFORM_ID:Linux>,$<COMPILE_LANG_AND_ID:CXX,GNU>>:-fno-gnu-unique>")
target_include_directories(SessionVoices PUBLIC "${STUDIO_PANEL}")
target_link_libraries(SessionVoices PRIVATE StudioSurface PUBLIC StudioEffectCore GuitarRecitals)
juce_add_plugin(AICleanGuitar
    COMPANY_NAME "AI Music Studio" BUNDLE_ID "com.aimusicstudio.aicleanguitar"
    IS_SYNTH TRUE NEEDS_MIDI_INPUT TRUE NEEDS_MIDI_OUTPUT FALSE IS_MIDI_EFFECT FALSE
    VST3_CATEGORIES Instrument Guitar PLUGIN_MANUFACTURER_CODE AIms PLUGIN_CODE ACgt
    COPY_PLUGIN_AFTER_BUILD FALSE FORMATS VST3 PRODUCT_NAME "AI Clean Guitar")
target_sources(AICleanGuitar PRIVATE GuitarEntry.cpp)
mutagen_resource_version(AICleanGuitar)
target_link_libraries(AICleanGuitar PRIVATE SessionVoices)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(AICleanGuitar_VST3 PRIVATE
        "LINKER:--exclude-libs,libSessionVoices.a:libStudioEffectCore.a:libStudioSurface.a:libGuitarRecitals.a")
endif()
add_dependencies(StudioEffects AICleanGuitar_VST3)

add_executable(MutagenGuitarChecks EXCLUDE_FROM_ALL GuitarTests.cpp)
target_link_libraries(MutagenGuitarChecks PRIVATE SessionVoices)
