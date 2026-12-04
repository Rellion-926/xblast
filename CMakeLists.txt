cmake_minimum_required(VERSION 3.22)
project(xblast VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CTest)
find_package(Threads REQUIRED)
option(XBLAST_BUILD_RUNTIME "Build the Qualcomm QNN runtime and adapters" ON)
option(XBLAST_FINE_GRAINED_KV_PROFILE "Time every Target KV layer update" OFF)

add_library(xblast_state
  src/runtime/kv_window.cpp
  src/runtime/kv_cache.cpp
  src/runtime/request_resources.cpp
)
target_include_directories(xblast_state PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(xblast_state PUBLIC Threads::Threads)
target_compile_definitions(xblast_state PRIVATE
  XBLAST_FINE_GRAINED_KV_PROFILE=$<BOOL:${XBLAST_FINE_GRAINED_KV_PROFILE}>
)

if(XBLAST_BUILD_RUNTIME)
  set(QAIRT_SDK_ROOT "$ENV{QAIRT_SDK_ROOT}" CACHE PATH "Qualcomm AI Runtime SDK root")
  if(NOT EXISTS "${QAIRT_SDK_ROOT}/include/QNN/QnnInterface.h")
    message(FATAL_ERROR "Set QAIRT_SDK_ROOT to a QAIRT SDK, or use -DXBLAST_BUILD_RUNTIME=OFF for host state tests")
  endif()
  add_library(dflash_qnn_runtime
    src/runtime/persistent_arena.cpp
    src/runtime/qnn_runtime.cpp
    src/runtime/qwen3_tokenizer.cpp
    src/runtime/runtime_io.cpp
    src/runtime/runtime_session.cpp
  )
  add_library(xblast::runtime ALIAS dflash_qnn_runtime)
  target_include_directories(dflash_qnn_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${QAIRT_SDK_ROOT}/include/QNN
  )
  target_link_libraries(dflash_qnn_runtime PUBLIC xblast_state ${CMAKE_DL_LIBS})

  add_executable(dflash-runtime src/adapters/dflash_runtime.cpp)
  add_executable(xblast-eagle3 src/adapters/eagle_runtime.cpp)
  add_executable(xblast-mtp src/adapters/mtp_runtime.cpp)
  add_executable(xblast-mtp-2b src/adapters/mtp_runtime.cpp)
  target_compile_definitions(xblast-mtp PRIVATE XBLAST_MTP_HIDDEN_SIZE=1024)
  target_compile_definitions(xblast-mtp-2b PRIVATE XBLAST_MTP_HIDDEN_SIZE=2048)
  foreach(runtime_target dflash-runtime xblast-eagle3 xblast-mtp xblast-mtp-2b)
    target_link_libraries(${runtime_target} PRIVATE xblast::runtime)
    install(TARGETS ${runtime_target} RUNTIME DESTINATION bin)
  endforeach()
endif()

if(BUILD_TESTING)
  foreach(state_test kv_window kv_cache_ring snapshot resource_ladder cache_checkpoint handoff kv_width output_boundary)
    add_executable(${state_test}_test tests/${state_test}_test.cpp)
    target_link_libraries(${state_test}_test PRIVATE xblast_state)
    if(MSVC)
      target_compile_options(${state_test}_test PRIVATE /UNDEBUG)
    else()
      target_compile_options(${state_test}_test PRIVATE -UNDEBUG)
    endif()
    add_test(NAME ${state_test} COMMAND ${state_test}_test)
  endforeach()
endif()
