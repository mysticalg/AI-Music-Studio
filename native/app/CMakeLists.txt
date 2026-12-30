cmake_minimum_required(VERSION 3.22)

project(AIMusicStudioNative VERSION 0.4.22)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED JUCE_DIR)
  message(FATAL_ERROR "Set -DJUCE_DIR=/path/to/JUCE")
endif()

add_subdirectory(${JUCE_DIR} JUCE)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../plugins/AdvancedVSTi/Source/Hardware.png")
    set(MUTAGEN_CONSOLE_GRAPHICS "../../plugins/AdvancedVSTi/Source/Hardware.png")
endif()
juce_add_binary_data(MutagenStemWorker
    HEADER_NAME MutagenStemWorker.h
    NAMESPACE MutagenStemWorker
    SOURCES ../../scripts/rebuild/separate.py Assets/Keyboard.mtg Assets/Articulation.mtg
            Assets/Responses.mtg Assets/DrumResponses.mtg)
juce_add_binary_data(MutagenAssets
    SOURCES
        Assets/mutagen-logo-source.png
        Assets/mutagen-logo-80.png
        ${MUTAGEN_CONSOLE_GRAPHICS}
)

set(AIMS_HOST_COMPILE_DEFINITIONS
    JUCE_DISABLE_CAUTIOUS_PARAMETER_ID_CHECKING=1
    JUCE_PLUGINHOST_VST=0
    JUCE_PLUGINHOST_VST3=1
    JUCE_USE_CURL=0
    JUCE_USE_FLAC=1
    JUCE_USE_MP3AUDIOFORMAT=1
    JUCE_VST3_HOST_CROSS_PLATFORM_UID=1
    JUCE_WEB_BROWSER=0
)

if(WIN32)
  list(APPEND AIMS_HOST_COMPILE_DEFINITIONS
      JUCE_DIRECTSOUND=1
      JUCE_PLUGINHOST_AU=0
      JUCE_PLUGINHOST_LADSPA=0
      JUCE_PLUGINHOST_LV2=0
      JUCE_ASIO=1
      JUCE_ASIO_USE_EXTERNAL_SDK=0
      JUCE_WASAPI=1
      JUCE_WASAPI_EXCLUSIVE=1
  )
elseif(APPLE)
  list(APPEND AIMS_HOST_COMPILE_DEFINITIONS
      JUCE_PLUGINHOST_AU=1
      JUCE_PLUGINHOST_LADSPA=0
      JUCE_PLUGINHOST_LV2=0
  )
elseif(UNIX)
  list(APPEND AIMS_HOST_COMPILE_DEFINITIONS
      JUCE_PLUGINHOST_AU=0
      JUCE_PLUGINHOST_LADSPA=0
      JUCE_PLUGINHOST_LV2=0
      JUCE_ALSA=1
      JUCE_JACK=1
  )
endif()

add_library(AIMusicStudioNativeHostLib STATIC
    ../vst3host/Source/Main.cpp
)
target_include_directories(AIMusicStudioNativeHostLib SYSTEM PRIVATE
    "${JUCE_DIR}/modules/juce_audio_processors_headless/format_types/VST3_SDK")

target_compile_definitions(AIMusicStudioNativeHostLib
    PRIVATE
        AIMS_VST_HOST_BUILD_LIBRARY=1
        ${AIMS_HOST_COMPILE_DEFINITIONS}
)

target_link_libraries(AIMusicStudioNativeHostLib
    PRIVATE
        juce::juce_audio_devices
        juce::juce_audio_formats
        juce::juce_audio_processors
        juce::juce_audio_utils
        juce::juce_gui_extra
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

juce_add_gui_app(AIMusicStudioNative
    PRODUCT_NAME "Mutagen"
    COMPANY_NAME "Mutagen"
    BUNDLE_ID "com.mutagen.native"
    ICON_BIG "${CMAKE_CURRENT_SOURCE_DIR}/Assets/mutagen-logo-source.png"
    ICON_SMALL "${CMAKE_CURRENT_SOURCE_DIR}/Assets/mutagen-logo-80.png"
)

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
mutagen_resource_version(AIMusicStudioNative)

target_sources(AIMusicStudioNative
    PRIVATE
        Source/Main.cpp
        Source/MainWindow.cpp
        Source/MainWindow.h
        Source/PerformanceAnalysis.cpp
        Source/PerformanceAnalysis.h
        Source/InstrumentMatch.cpp
        Source/InstrumentMatch.h
        Source/KeyboardMatch.h
        Source/ChordRecovery.h
        Source/VoiceTracing.h
        Source/StemSeparation.cpp
        Source/StemSeparation.h
        Source/RenderMatch.cpp
        Source/MixFeedback.cpp
        Source/PresetMatch.cpp
        Source/PresetMatch.h
        Source/PersonalPads.cpp
        Source/PersonalPads.h
        Source/DrumResponses.cpp
        Source/DrumResponses.h
        Source/AudioExport.cpp
        Source/AudioExport.h
        Source/BundledContent.h
        Source/BundledContent.cpp
        Source/AIClient.cpp
        Source/AIClient.h
        Source/AceStepClient.cpp
        Source/AceStepClient.h
        Source/AutomationEditorComponent.cpp
        Source/AutomationEditorComponent.h
        Source/ArrangementOverviewComponent.cpp
        Source/ArrangementOverviewComponent.h
        Source/PlaybackScroll.h
        Source/MidiFileIO.cpp
        Source/MidiFileIO.h
        Source/CprFileIO.cpp
        Source/CprFileIO.h
        Source/CprPresetCapture.cpp
        Source/CprPresetCapture.h
        Source/CprRecoveredPresets.cpp
        Source/CprRecoveredPresets.h
        Source/MixerComponent.cpp
        Source/MixerComponent.h
        Source/SpectrumPanel.cpp
        Source/SpectrumPanel.h
        Source/NativeVstHostSession.cpp
        Source/NativeVstHostSession.h
        Source/PianoRollComponent.cpp
        Source/PianoRollComponent.h
        Source/ProjectModel.cpp
        Source/ProjectModel.h
        Source/ImportedClips.h
        Source/SampleFileIO.cpp
        Source/SampleFileIO.h
        Source/SampleTimelineComponent.cpp
        Source/SampleTimelineComponent.h
)

target_compile_definitions(AIMusicStudioNative
    PRIVATE
        MUTAGEN_APP_VERSION="${PROJECT_VERSION}"
        JUCE_USE_CURL=0
        JUCE_WEB_BROWSER=0
        ${AIMS_HOST_COMPILE_DEFINITIONS}
)

target_link_libraries(AIMusicStudioNative
    PRIVATE
        AIMusicStudioNativeHostLib
        MutagenAssets
        MutagenStemWorker
        juce::juce_cryptography
        juce::juce_dsp
        juce::juce_audio_basics
        juce::juce_audio_formats
        juce::juce_data_structures
        juce::juce_gui_extra
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

option(MUTAGEN_BUILD_CLI "Build the offline command-line application" OFF)

# Deterministic signal tests and optional screenshots. No audio device needed.
add_executable(MutagenSpectrumChecks EXCLUDE_FROM_ALL
    Source/SpectrumTests.cpp Source/SpectrumPanel.cpp)
target_compile_definitions(MutagenSpectrumChecks PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
target_link_libraries(MutagenSpectrumChecks PRIVATE
    juce::juce_dsp juce::juce_gui_basics juce::juce_recommended_config_flags)

# Share the release roster in scripts/build_bundled_vsti.py. Ignore
# unrelated third-party plugins even in a shared installation.
set(cli_plugins "AI Clean Guitar")
foreach(source ../../plugins/AdvancedVSTi ../fx)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}/CMakeLists.txt")
    file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/${source}/CMakeLists.txt" definitions
         REGEX "^add_ai_music_(fx_)?vst3\\(")
    foreach(line IN LISTS definitions)
        string(REGEX MATCH "\"([^\"]+)\"" product "${line}")
        list(APPEND cli_plugins "${CMAKE_MATCH_1}")
    endforeach()
endforeach()
if(WIN32)
    list(APPEND cli_plugins "AI Legacy FX" "AI Legacy Instrument")
endif()
list(JOIN cli_plugins "|" cli_roster)
target_compile_definitions(AIMusicStudioNative PRIVATE MUTAGEN_CLI_ROSTER="${cli_roster}")

if(MUTAGEN_BUILD_CLI)
    juce_add_console_app(MutagenCLI PRODUCT_NAME "mutagen-cli")
    set_target_properties(MutagenCLI PROPERTIES OUTPUT_NAME "mutagen-cli")
    mutagen_resource_version(MutagenCLI)
    target_sources(MutagenCLI PRIVATE
        Source/cli/Main.cpp
        Source/StemSeparation.cpp
        Source/RenderMatch.cpp
        Source/MixFeedback.cpp
        Source/PresetMatch.cpp
        Source/PersonalPads.cpp
        Source/DrumResponses.cpp
        Source/PerformanceAnalysis.cpp
        Source/InstrumentMatch.cpp
        Source/ProjectModel.cpp
        Source/NativeVstHostSession.cpp
        Source/SampleFileIO.cpp
        Source/CprFileIO.cpp
        Source/CprPresetCapture.cpp
        Source/CprRecoveredPresets.cpp
        Source/AudioExport.cpp)
    target_compile_definitions(MutagenCLI PRIVATE
        MUTAGEN_CLI_ROSTER="${cli_roster}"
        MUTAGEN_APP_VERSION="${PROJECT_VERSION}"
        ${AIMS_HOST_COMPILE_DEFINITIONS})
    target_link_libraries(MutagenCLI PRIVATE
        AIMusicStudioNativeHostLib
        MutagenStemWorker
        juce::juce_cryptography
        juce::juce_dsp
        juce::juce_audio_formats
        juce::juce_audio_processors
        juce::juce_recommended_config_flags)
    # Run against a staged plug-in directory. The test uses a private,
    # device-free sequencer and an isolated project.
    add_executable(MutagenHostChecks EXCLUDE_FROM_ALL
        Source/ArrangementOverviewComponent.cpp Source/PlaybackScrollTests.cpp
        Source/PianoRollComponent.cpp Source/VelocityTests.cpp
        Source/HostTests.cpp Source/ProjectModel.cpp Source/NativeVstHostSession.cpp
        Source/SampleFileIO.cpp Source/AudioExport.cpp)
    target_compile_definitions(MutagenHostChecks PRIVATE ${AIMS_HOST_COMPILE_DEFINITIONS})
    target_link_libraries(MutagenHostChecks PRIVATE AIMusicStudioNativeHostLib
        juce::juce_audio_formats juce::juce_audio_processors juce::juce_recommended_config_flags)
endif()
