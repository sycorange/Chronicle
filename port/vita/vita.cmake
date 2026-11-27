# The PS Vita homebrew build, included by port/CMakeLists.txt with VitaSDK's toolchain
# ($VITASDK/share/vita.toolchain.cmake). Phase 1 of the Vita port: the game and Kazarov compiled for
# the Vita's 32-bit Cortex-A9, with a renderer that draws nothing (vita/src/gfx_null.cpp), so the game
# can boot and report how much memory and CPU it needs.

set(DC_VITA_DIR ${CMAKE_CURRENT_LIST_DIR})
include("$ENV{VITASDK}/share/vita.cmake" REQUIRED)
# The Vita has no POSIX mmap either; simdjson's optional mmap wrapper is unused by fastgltf, and the
# patch (from the Switch build's) removes it.
set(CMAKE_PROJECT_simdjson_INCLUDE_BEFORE "${CMAKE_CURRENT_LIST_DIR}/patch_simdjson.cmake")

set(VITA_APP_NAME "Chronicle")
set(VITA_TITLEID "DCLOUD001")
set(VITA_VERSION "00.10")

# What newlib lacks of POSIX (vita_compat.h), ahead of every unit.
include_directories(BEFORE SYSTEM ${DC_VITA_DIR}/include)
add_compile_options("SHELL:-include \"${DC_VITA_DIR}/include/vita_compat.h\"")
# The Cortex-A9 with NEON; plain char signed, as on the PS2.
add_compile_options(-mcpu=cortex-a9 -mfpu=neon -fsigned-char)

# Kazarov's host library with the units that need an operating system's virtual memory replaced by
# Vita ones, and the renderer replaced by the one that draws nothing.
function(dc_vita_host target)
    set_source_files_properties(${KZ_PORT_ROOT}/platform/memory.cpp PROPERTIES HEADER_FILE_ONLY ON)
    target_sources(${target} PRIVATE ${DC_VITA_DIR}/src/memory.cpp
        ${DC_VITA_DIR}/src/gfx_null.cpp)
endfunction()

function(dc_vita_port target)
    target_sources(${target} PRIVATE ${DC_VITA_DIR}/src/assert.cpp ${DC_VITA_DIR}/src/discord.cpp
        ${DC_VITA_DIR}/src/firstrun.cpp ${DC_VITA_DIR}/src/main.cpp)
endfunction()

# darkcloud.vpk: the executable as a signed SELF with its title for the LiveArea.
function(dc_vita_vpk target)
    target_link_libraries(${target} PRIVATE
        SceAppMgr_stub SceAppUtil_stub SceAudio_stub SceAudioIn_stub SceCtrl_stub SceCommonDialog_stub
        SceDisplay_stub SceGxm_stub SceHid_stub SceIme_stub SceKernelDmacMgr_stub SceMotion_stub
        ScePower_stub SceSysmodule_stub SceTouch_stub SceLibKernel_stub pthread m)
    vita_create_self(eboot.bin ${target} UNSAFE)
    # lang/ and glyphs/ go beside the executable (app0:), where the game reads them on every platform.
    set(bundled "")
    foreach(folder lang glyphs)
        file(GLOB_RECURSE files RELATIVE ${CMAKE_SOURCE_DIR}/port/${folder} CONFIGURE_DEPENDS
            ${CMAKE_SOURCE_DIR}/port/${folder}/*)
        foreach(file IN LISTS files)
            list(APPEND bundled FILE ${CMAKE_SOURCE_DIR}/port/${folder}/${file} ${folder}/${file})
        endforeach()
    endforeach()
    list(APPEND bundled FILE ${CMAKE_SOURCE_DIR}/tools/font/ChronicleSharp-Bold.ttf lang/font.ttf
        FILE ${CMAKE_SOURCE_DIR}/tools/font/ChronicleSharp-Regular.ttf lang/font_thin.ttf)
    vita_create_vpk(darkcloud.vpk ${VITA_TITLEID} eboot.bin
        VERSION ${VITA_VERSION}
        NAME ${VITA_APP_NAME}
        ${bundled}
        FILE ${DC_VITA_DIR}/sce_sys/icon0.png sce_sys/icon0.png
        FILE ${DC_VITA_DIR}/sce_sys/livearea/contents/bg.png sce_sys/livearea/contents/bg.png
        FILE ${DC_VITA_DIR}/sce_sys/livearea/contents/startup.png sce_sys/livearea/contents/startup.png
        FILE ${DC_VITA_DIR}/sce_sys/livearea/contents/template.xml sce_sys/livearea/contents/template.xml)
endfunction()
