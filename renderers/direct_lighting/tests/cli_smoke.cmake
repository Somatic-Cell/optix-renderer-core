file(MAKE_DIRECTORY "${TEST_DIRECTORY}")
file(READ "${SCENE_CONFIG}" document)
string(JSON document SET "${document}" renderer width 32)
string(JSON document SET "${document}" renderer height 24)
string(JSON document SET "${document}" renderer light_samples 2)
string(JSON document SET "${document}" output path "\"frame.png\"")
set(config "${TEST_DIRECTORY}/scene.json")
set(output "${TEST_DIRECTORY}/frame.png")
file(WRITE "${config}" "${document}")
file(REMOVE "${output}")
execute_process(
    COMMAND "${EXECUTABLE}" --config "${config}"
    COMMAND_ERROR_IS_FATAL ANY
)
file(READ "${output}" header HEX LIMIT 26)
# PNG のシグネチャと IHDR で 32×24 の RGB8 を確認する．
if(NOT header STREQUAL "89504e470d0a1a0a0000000d4948445200000020000000180802")
    message(FATAL_ERROR "Unexpected PNG header: ${header}")
endif()
