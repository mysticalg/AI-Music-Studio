cmake_minimum_required(VERSION 3.22)
project(MutagenLegacyFX VERSION 0.4.22 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "The legacy VST2 proxies require a Windows x64 MSVC build. Build host/ separately with -A Win32.")
endif()
if(NOT DEFINED JUCE_DIR)
  message(FATAL_ERROR "Set JUCE_DIR to an existing JUCE source directory")
endif()
set(MUTAGEN_LEGACY_HELPER "" CACHE FILEPATH "Release Win32 /MT legacy_bridge_x86.exe built from host/")
if(NOT EXISTS "${MUTAGEN_LEGACY_HELPER}" OR IS_DIRECTORY "${MUTAGEN_LEGACY_HELPER}")
  message(FATAL_ERROR "Build host/ with -A Win32, then set MUTAGEN_LEGACY_HELPER to its Release/legacy_bridge_x86.exe")
endif()
add_subdirectory("${JUCE_DIR}" JUCE)
juce_add_plugin(MutagenLegacyFX
  COMPANY_NAME "Mutagen"
  BUNDLE_ID com.mutagen.legacyfx
  PLUGIN_MANUFACTURER_CODE Mtgn
  PLUGIN_CODE LgFx
  FORMATS VST3
  PRODUCT_NAME "AI Legacy FX"
  IS_SYNTH FALSE
  NEEDS_MIDI_INPUT FALSE
  NEEDS_MIDI_OUTPUT FALSE
  IS_MIDI_EFFECT FALSE
  COPY_PLUGIN_AFTER_BUILD FALSE)
juce_generate_juce_header(MutagenLegacyFX)
target_sources(MutagenLegacyFX PRIVATE PluginProcessor.cpp LegacyBridgeProtocol.h)
target_compile_definitions(MutagenLegacyFX PUBLIC
  JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0
  NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(MutagenLegacyFX PRIVATE juce::juce_audio_utils
  PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags)
juce_add_plugin(MutagenLegacyInstrument
  COMPANY_NAME "Mutagen" BUNDLE_ID com.mutagen.legacyinstrument
  PLUGIN_MANUFACTURER_CODE Mtgn PLUGIN_CODE LgIn
  FORMATS VST3 PRODUCT_NAME "AI Legacy Instrument"
  IS_SYNTH TRUE NEEDS_MIDI_INPUT TRUE NEEDS_MIDI_OUTPUT FALSE
  IS_MIDI_EFFECT FALSE COPY_PLUGIN_AFTER_BUILD FALSE)
juce_generate_juce_header(MutagenLegacyInstrument)
target_sources(MutagenLegacyInstrument PRIVATE PluginProcessor.cpp LegacyBridgeProtocol.h LegacyInstrumentProtocol.h)
target_compile_definitions(MutagenLegacyInstrument PUBLIC
  MUTAGEN_LEGACY_INSTRUMENT=1 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0 NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(MutagenLegacyInstrument PRIVATE juce::juce_audio_utils
  PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags)
juce_add_console_app(LegacyFXStateWriter PRODUCT_NAME "LegacyFXStateWriter")
target_sources(LegacyFXStateWriter PRIVATE StateWriter.cpp)
target_compile_definitions(LegacyFXStateWriter PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_PLUGINHOST_VST=0 JUCE_PLUGINHOST_VST3=1)
target_link_libraries(LegacyFXStateWriter PRIVATE juce::juce_audio_utils
  PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags)

# The helper has a static x86 runtime, so the normal x64 app redistributables
# suffice. Bundle its source notice beside each independently usable proxy.
add_custom_target(LegacyBridgeBundles)
foreach(proxy MutagenLegacyFX MutagenLegacyInstrument)
  set(runtime_commands
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${proxy}_VST3>/../Resources"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MUTAGEN_LEGACY_HELPER}"
      "$<TARGET_FILE_DIR:${proxy}_VST3>/../Resources/legacy_bridge_x86.exe"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/host/COPYING"
      "$<TARGET_FILE_DIR:${proxy}_VST3>/../Resources/COPYING"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/README.md"
      "$<TARGET_FILE_DIR:${proxy}_VST3>/../Resources/LegacyBridge-README.md")
  add_custom_command(TARGET ${proxy}_VST3 POST_BUILD ${runtime_commands} VERBATIM)
  # Always refresh a rebuilt helper, even when the x64 module is up to date.
  add_custom_target(${proxy}Runtime ${runtime_commands} DEPENDS ${proxy}_VST3 VERBATIM)
  add_dependencies(LegacyBridgeBundles ${proxy}Runtime)
endforeach()
