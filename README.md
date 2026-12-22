# co26-blindsig

A Rust implementation, in progress, of the round-optimal lattice blind signature of Jeudy and
Sanders, "Tag-Friendly Lattice Sampler and Applications" (Asiacrypt 2026, ePrint 2026/083,
Appendix B), called CO26 below.

**Research prototype.** Not audited, not constant time, floating-point samplers. Do not use it
to protect anything.

The code is written from the paper. The authors' C implementation of the sampler and of the
standard-model signature (GPL-3) is used only as a reference to compare against in tests; none
of its code is copied here.
