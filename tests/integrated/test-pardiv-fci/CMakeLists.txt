bout_add_integrated_test(
  test-pardiv-fci
  SOURCES test_pardiv_fci.cxx
  USE_RUNTEST USE_DATA_BOUT_INP
  REQUIRES BOUT_HAS_PETSC
  REQUIRES BOUT_USE_METRIC_3D
  EXTRA_FILES rotating-ellipse.py test_pardiv_fci.py
  PROCESSORS 2
)
