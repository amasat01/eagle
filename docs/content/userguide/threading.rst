Threading
=========

This page covers eagle's objects; :doc:`../concepts-and-reference/graphs-host-dispatch-threads` tells the same model with the pool and the schedules in detail.

The rule is the same for every object that owns a run: one object, one caller
at a time. Separate objects run in parallel without any care.

A host graph (``eagle::cpu::Graph``), a host schedule and every object that
guards a run hold a non-blocking ``eagle::util::BusyGuard``. A second thread
that enters while one call is in flight gets ``eagle::util::Busy``; it is never
queued behind the first and never handed a half-built state. Two objects run
side by side; one object shared by two threads refuses the second caller unless
it waits for the first to return.

A graph's runs stay ordered across threads: the first stage of each run waits
on the device for the run before it, whichever thread launched it. One
exception couples threads: a host-synchronized node syncs the whole device, so it also waits for every other
thread's GPU work.

Host threads
------------

Host stages run on eagle's own thread pool, created at the first launch that
needs more than one thread. Its threads wait for work by spinning briefly and
then sleeping, so on a busy machine an idle eagle thread gives its core back.

How many threads a stage uses is measured, not configured. The first launch of a
built stage runs on the calling thread and is timed; later launches use one
thread for every 40 µs of that serial time, up to the budget. A stage cheaper
than that (a one-sample fork in a per-step hook, say) keeps running on the
calling thread, with no thread woken. Rebinding a graph measures again.

The budget is one number. ``eagle::exec::host_max_threads()`` reads it and takes the first of these
that applies: one, when called from inside an OpenMP region; the process-wide setting
(``eagle::exec::host_threads_setting()``, 0 means unset); the team of the calling thread, when it has set
one; ``OMP_NUM_THREADS``, read once; the physical cores this process may use, capped by the container's
CPU quota. The door's ``eg_host_threads(ctx, N)`` caps the launches of that one context only.
A launch from inside another host launch, or while another thread's launch
holds the pool, runs on its own thread, so launches never nest and never wait
for each other. Inside your own OpenMP parallel region, launch from one thread
(or hand the graph over as a host table); every thread
that launches there would otherwise compete for the pool.
A build of eagle without OpenMP keeps the same pool and gives the same results: it has no OpenMP region to see, so
every launch takes the budget above.

``fork`` is supported: the child builds its own pool at its first launch, and
eagle's launches make no OpenMP call. Forking while another thread makes its
first call into an OpenMP runtime (an OpenMP-backed op, or your own parallel
region) can hang the child under libomp: that is a limit of the runtime, not of eagle.
