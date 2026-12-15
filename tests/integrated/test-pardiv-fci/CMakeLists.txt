bout_add_integrated_test(
  test-pardiv-fci
  SOURCES test_pardiv_fci.cxx
  USE_DATA_BOUT_INP
  REQUIRES BOUT_HAS_PETSC
  REQUIRES BOUT_USE_METRIC_3D
  REQUIRES zoidberg_FOUND
)

if(zoidberg_FOUND)
  set(gridfile ${CMAKE_CURRENT_BINARY_DIR}/grid.fci.nc)
  add_custom_command(
    OUTPUT ${gridfile}
    COMMAND
      ${CMAKE_COMMAND} -E env PYTHONPATH=${BOUT_PYTHONPATH}:$ENV{PYTHONPATH}
      ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/rotating-ellipse.py -o ${gridfile}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS
      ${CMAKE_CURRENT_BINARY_DIR}/../../../tools/pylib/boutconfig/__init__.py
    DEPENDS rotating-ellipse.py
    IMPLICIT_DEPENDS ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Creating test-pardiv-fci grid file"
  )
  add_custom_target(test-pardiv-fci-grid DEPENDS ${gridfile})
  add_dependencies(test-pardiv-fci test-pardiv-fci-grid)
endif()
