foreach(test IN ITEMS mutual_information_test rnnt_loss_test compatibility_test)
  add_test(NAME ${test}_py
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/${test}.py")
  set_tests_properties(${test}_py PROPERTIES ENVIRONMENT_MODIFICATION
    "PYTHONPATH=path_list_prepend:${PROJECT_SOURCE_DIR}/fast_rnnt/python;PYTHONPATH=path_list_prepend:$<TARGET_FILE_DIR:_fast_rnnt_native>")
endforeach()
