cmake_minimum_required(VERSION 3.22)
project(MutagenLegacyHelper VERSION 0.4.22 LANGUAGES CXX)

if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 4)
  message(FATAL_ERROR "Configure this helper with a Windows MSVC generator and -A Win32.")
endif()

add_executable(legacy_bridge_x86 legacy_bridge_x86.cpp
  LegacyBridgeProtocol.h LegacyInstrumentProtocol.h aeffectx.h)
target_compile_features(legacy_bridge_x86 PRIVATE cxx_std_20)
# An x86 helper must not depend on the app's x64 VC runtime DLLs.
set_property(TARGET legacy_bridge_x86 PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
target_compile_options(legacy_bridge_x86 PRIVATE /utf-8)
target_link_libraries(legacy_bridge_x86 PRIVATE ole32 user32)
