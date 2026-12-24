# Why scheduling is infrastructure

Graph capture, scheduling, divergent execution and the mapping to hardware belong to eagle, not to the application.

An application states one step of one sample and what each argument is. eagle works out the rest: the graph of nodes and
what depends on what, the recorded replay ([CUDA graphs](cuda_graphs)), what to do when
samples finish at different times ([compaction](/content/concepts-and-reference/cpp-api-reference)), and which backend runs it.
The backend is reached only through the C door (`eagle/door/eg_door.h`).

Two things follow. A new domain does not bring its own launch code, so eagle does not grow with the number of
applications. And a scientist does not tune thread layouts to get a divergent ensemble to stay busy.

Code that reimplements any of this inside an example or an application is a sign the infrastructure is missing something.
Report the gap; do not work around it. The review rule is in [How we build](https://amasat01.github.io/raptor/content/principles.html).
