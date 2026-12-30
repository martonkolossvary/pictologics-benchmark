"""The morphology split run: OMBB and MVEE timed apart from the other morphology.

Only three libraries calculate the four OMBB and MVEE density features.  This
supplement run times the morphology group of these libraries again, with a
timer around the OMBB code and the MVEE code of each library.  The release
lock binds the adapters and the controller, so this package changes neither:
it wraps them.  The method is in ``docs/timing_method.md``.

This file runs in the library environments too (Python 3.10 and later).
"""

# The libraries that calculate OMBB and MVEE, in the adapter order of the release.
ADAPTERS = ("pictologics", "mirp", "medimage")
GROUP = "group_morphology"
# The scope of a result package, and the end of its folder name.
SCOPE = "morphology-split"
# The end of each run ID, and the run kind of a machine folder.
RUN_KIND = "morphology_split"
RESULT_FOLDER = "morphology-split-results"
WORKER = "bench.morphology_split.worker"
