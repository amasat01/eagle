/* SPDX-License-Identifier: Apache-2.0 */

/**
 * @file eg_door.h
 * @brief Eagle's C door: the one API a generated binding calls to run units.
 *        C11, POD only, no C++ crosses. Versioned by EG_DOOR_VERSION_MAJOR.
 *
 * RULES (every function below follows them).
 *  - Every function takes the context first and returns an ``eg_status``.
 *  - A non-OK status leaves its reason in the context, as text for a person;
 *    ``eg_error`` is the one function that reads it. Nothing else is text:
 *    settings, options and reports are structs, enums and arrays.
 *  - Arrays of unknown length use the two-call protocol: call with a NULL
 *    buffer and capacity 0 to get the length, then call again with a buffer.
 *  - STRUCTS. Every struct that crosses the door starts with ``uint32_t
 *    struct_size``, a struct that travels in an array included. The caller
 *    sets it to its own ``sizeof``; the door accepts exactly its own
 *    ``sizeof``, on input and on output alike, and refuses any other size
 *    BAD_REQUEST before it reads or writes a member: ``<struct>: size N, this
 *    door's is M``. On a refusal the door writes nothing. INPUT: the door
 *    reads every member. OUTPUT: the door writes the whole struct,
 *    ``struct_size`` included, and no byte past it. A ``flags`` bit the door
 *    does not know is refused (EG_BAD_REQUEST), never ignored.
 *  - ARRAYS of a crossing struct: every element has the struct's size. The
 *    door checks element 0 of an INPUT array before it addresses any other
 *    element, then each element before it reads it (``<struct>[k]: size N,
 *    this door's is M``). Every element of an OUTPUT array the door hands out
 *    carries the door's size; its reader checks element 0's ``struct_size``
 *    against its own ``sizeof`` before it addresses element 1.
 *  - RESERVED members (``reservedN``) fill every gap, so no crossing struct
 *    has implicit padding. On input a reserved member must be 0: a non-zero
 *    one is refused BAD_REQUEST, ``<struct>.reservedN: not 0``. On output the
 *    door writes 0.
 *  - VERSION. ``EG_DOOR_VERSION_MAJOR`` is the one counter of this door. Any
 *    change of a function, struct, enum value or flag moves it; nothing is
 *    appended within a major. A caller names the major it was built for in
 *    ``eg_ctx_settings.abi_major``; any other value, smaller or larger, is
 *    refused by name, stating both. The unit meta a unit library carries has
 *    its own counter, EG_META_SCHEMA_MAJOR.
 *  - No callbacks, except the ones a caller hands over on purpose: a host
 *    node's ``eg_host_fn`` and ``eg_host_vjp_fn`` (see ``eg_host_node_new``)
 *    and its release function, and a plane's deleter. A host node's function
 *    and vjp run on the thread that made the door call that reached them,
 *    while the context's lock is held. A plane's deleter and a host node's
 *    release function run once, after the call that dropped the last
 *    reference has released the lock, so they may take any lock and call the
 *    door on that context; the deleter of a DLPack export runs on the thread
 *    of the export's consumer. A binding may release its interpreter lock
 *    around every call.
 *  - THREADS. A context and its handles may be used from any number of
 *    threads: calls on one context run one at a time, a second thread waiting
 *    until the running call returns (no order between waiting threads);
 *    nothing else is locked per call. ``eg_error`` reports the reason of the
 *    CALLING thread's own last non-OK call, so another thread's call never
 *    overwrites it. A host node's function must not call the door on that
 *    context (it is refused BAD_REQUEST, not waited for). Different contexts
 *    run concurrently. A graph's host table runs on any thread of an OpenMP
 *    region outside the lock, gated against ``eg_bind`` and ``eg_clear`` (see
 *    ``eg_graph_host_table``).
 *  - PROCESS-WIDE STATE, all of it: the host worker pool, shared by all
 *    contexts (each context states its own thread count, passed per launch);
 *    and, per library copy, the table of open unit libraries and the list of
 *    device frees a caller's stream capture holds back (see
 *    EG_STREAM_DRIVER_DEFAULT), each under its own lock. Everything else
 *    lives in a context, among it the table of child graphs: the handle of
 *    every driver graph that a live graph or the open recording holds as a
 *    child graph, with the memory it was declared over
 * (``eg_record_child_graph``).
 *  - Fork: a context belongs to the process that made it. In a forked child
 *    every call on it is refused except ``eg_error`` and ``eg_ctx_free``
 *    (which then frees host memory only: no device call, no thread join).
 *  - Handles belong to the context that made them; a handle of another
 *    context is refused. Every ``*_free`` is NULL-safe and returns EG_OK.
 *  - Arrays cross by DLPack only (``DLManagedTensorVersioned``, DLPack >= 1.0).
 *  - MEMBERS. A plane lives on a MEMBER of its context, named by a member id:
 *    a number the context gives, which a caller reads from
 *    ``eg_ctx_info.member`` and passes back in ``eg_plane_desc.device``, or
 *    leaves at EG_DEVICE_DEFAULT. A member id is not a device number of a
 *    driver and is never computed by a caller. What a member is (host memory,
 *    or a device of which kind and driver ordinal) is what ``eg_ctx_info``
 *    reports. A context has one member: the host for a host-only
 *    context, else the device it was made on; a plane asked on another member
 *    is refused by name.
 *  - ``eg_ctx_info``, ``eg_library_info``, ``eg_device_props`` and
 *    ``eg_plan_counters`` are each both a struct tag and a function name; C++
 *    callers write ``struct eg_ctx_info`` for the struct.
 *
 * GROUPS. The HOST group is complete. The DEVICE group is declared with one
 * line each; its calls map onto the ``eagle-backend/1`` seam handles.
 */
#ifndef EG_DOOR_H
#define EG_DOOR_H

#include <stddef.h>
#include <stdint.h>

#include "eg_unit_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- version ------------------------------------------------------------- */

/** The major version of this door; a caller names it in ``eg_ctx_settings.abi_major``. */
#define EG_DOOR_VERSION_MAJOR 11u

/* ---- status: one value per refusal kind ---------------------------------- */

/** The result of every door call: EG_OK, or one of the three refusal kinds below. */
typedef int32_t eg_status;
/** Done. */
#define EG_OK 0
/** NOT WRITTEN: eagle does not do this (a feature, flag, dtype, role or
 *  device kind this build lacks). The request may be valid elsewhere. */
#define EG_NOT_WRITTEN 1
/** BAD REQUEST: the caller's input is wrong (a bad handle, a missing or
 *  mistyped binding, a shape that disagrees with the unit's meta, a buffer
 *  too small, a wrong thread or process, an unknown flag). */
#define EG_BAD_REQUEST 2
/** FAULT: the request was valid but failed while running (a driver error,
 *  out of memory, a library that does not load, no usable device). */
#define EG_FAULT 3

/* ---- opaque handles ------------------------------------------------------ */

typedef struct eg_ctx_s eg_ctx;       /**< all state: settings, host team, device, stream, caches, errors */
typedef struct eg_unit_s eg_unit;     /**< one loaded unit (its stage units included) with its typed meta */
typedef struct eg_plane_s eg_plane;   /**< one array taken from DLPack; reference-counted inside eagle */
typedef struct eg_plan_s eg_plan;     /**< a unit under one structure over fixed partitions, plus its bindings */
typedef struct eg_runner_s eg_runner; /**< a run-until-done loop over bound plans; keeps its record */
typedef struct eg_graph_s eg_graph;   /**< a recorded sequence of door calls, replayed as one */
typedef struct eg_gemm_s eg_gemm;     /**< a matrix product: stored shapes, flags and width, and on a device the stream's cuBLAS handle */
typedef struct eg_fft_s eg_fft;       /**< a transform plan: kind, norm, shape and axes, and on a device its cuFFT plans */
typedef struct eg_event_s eg_event;   /**< a mark on a stream that other streams wait for and that gives times, see ``eg_event_new`` */
typedef struct eg_host_node_s eg_host_node;   /**< a caller's callback (and optional vjp) the door runs as one node, see ``eg_host_node_new`` */

/** DLPack >= 1.0 managed tensor (dlpack.h). Only a pointer crosses. */
struct DLManagedTensorVersioned;

/* ---- enums --------------------------------------------------------------- */

/** How a plan runs. */
typedef int32_t eg_structure;
#define EG_STRUCTURE_HOST_TEAM 0   /**< eagle's host team over contiguous tiles */
#define EG_STRUCTURE_HOST_SERIAL 1 /**< one serial call per partition: the correctness reference */
#define EG_STRUCTURE_DEVICE 2      /**< one device launch per partition (device group) */

/** Order of a sum over samples. */
typedef int32_t eg_reduce_policy;
#define EG_REDUCE_COMPENSATED 0 /**< compensated, canonical order (the default) */
#define EG_REDUCE_FIXED 1       /**< plain sum in a fixed leaf order */

/** How a recorded runner reverses its steps (``eg_runner_desc.steps_reverse``). */
typedef int32_t eg_steps_reverse;
#define EG_STEPS_REVERSE_PER_STEP 0 /**< one reverse call per recorded step */
#define EG_STEPS_REVERSE_FUSED 1    /**< one K-step reverse call per window of K steps (needs EG_RUN_RECORD) */
#define EG_STEPS_REVERSE_AUTO 2 /**< FUSED or PER_STEP, chosen at eg_runner_new from the unit's measured table; the choice is
                                     reported by eg_runner_figures */

/** How a runner treats the step at which a sample stops (``eg_runner_desc.events``). */
typedef int32_t eg_events;
#define EG_EVENTS_STEP 0   /**< a sample stops at the step its mask was set */
#define EG_EVENTS_REFINE 1 /**< locate each stop inside its stop step; a plain run takes exactly the derived units
                              TAPE (window 1), REFINE_NEWTON and STATE_GUARD_VJP; a recorded run adds the reverse ones */

/** Per-sample event status of a refine run (``eg_run_events``, int8). After an
 *  eg_run that returned OK a caller sees only 1 and 2, and 3 with
 *  EG_NO_EVENT_ZERO: a run where any sample has 4 or 5, or 3 under
 *  EG_NO_EVENT_REFUSE, returns BAD_REQUEST naming the first such sample. */
#define EG_EVENT_PENDING 0  /**< not evaluated */
#define EG_EVENT_REFINED 1  /**< found inside the stop step */
#define EG_EVENT_AT_STEP 2  /**< found at the step's end, within tolerance */
#define EG_EVENT_NONE 3     /**< never stopped, stopped before any step, or no guard crossed */
#define EG_EVENT_GRAZE 4    /**< a tangent crossing: the event time is not differentiable */
#define EG_EVENT_TWO 5      /**< two guards cross inside the tolerance in one step */

/** What a refine run does with a sample that has no crossing in its stop step. */
typedef int32_t eg_no_event;
#define EG_NO_EVENT_REFUSE 0 /**< a sample with no crossing in its stop step is refused */
#define EG_NO_EVENT_ZERO 1   /**< its stop stays the stepped one */

/** The launch shape a run took. */
typedef int32_t eg_run_mode;
#define EG_MODE_HOST 0      /**< the host loop */
#define EG_MODE_BAND 1      /**< device: the WHILE-graph / policy path */
#define EG_MODE_FUSED_ONE 2 /**< device: one fused launch, no graph */
#define EG_MODE_PERSIST 3   /**< device: the persistent entry, no graph */
#define EG_MODE_RECORD 4    /**< a run of an EG_RUN_RECORD runner (host or device): the recording forward */
#define EG_MODE_REFINE 5    /**< a run with events REFINE (host or device): the forward and the refine pass */

/** The kind of a recorded conditional (``eg_cond_desc.kind``). */
typedef int32_t eg_cond_kind;
#define EG_COND_IF 0      /**< one arm, taken when the test holds */
#define EG_COND_IF_ELSE 1 /**< two arms: the first when the test holds, the second otherwise (needs EG_CAP_COND_IF_ELSE) */
#define EG_COND_WHILE 2   /**< a loop whose body repeats while the test holds */
#define EG_COND_SWITCH 3  /**< ``n_arms`` arms, the one ``cell[cell_index]`` names is taken (needs EG_CAP_COND_SWITCH) */

/** Capability bits (``eg_ctx_info.capabilities``). */
#define EG_CAP_HOST (UINT64_C(1) << 0)
#define EG_CAP_DEVICE (UINT64_C(1) << 1)
#define EG_CAP_COND_IF_ELSE (UINT64_C(1) << 2)
#define EG_CAP_COND_SWITCH (UINT64_C(1) << 3)

/* ---- structs ------------------------------------------------------------- */

/** INPUT to ``eg_unit_load``. */
struct eg_unit_load_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;                 /**< none defined: must be 0 */
    const char* path;               /**< the unit library */
    const struct eg_unit_ref* unit; /**< which unit of the library, by name + digest */
    eg_unit* const* deps;           /**< already-loaded units its stages name */
    int32_t n_deps;  /**< entries of ``deps`` */
    int32_t reserved0;  /**< reserved: 0 on input, written 0 on output */
};

/** Settings flags. */
#define EG_CTX_DEVICE (1u << 0) /**< ``device`` is the driver ordinal of the device to make the context on (device group); clear: host only */

/** INPUT to ``eg_ctx_new``. Zero-filled with ``struct_size`` and ``abi_major``
 * set, it is a host-only context. */
struct eg_ctx_settings {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;        /**< EG_CTX_* */
    uint32_t abi_major;    /**< EG_DOOR_VERSION_MAJOR the caller was built for */
    int32_t device; /**< With EG_CTX_DEVICE: the driver ordinal, >= 0, of the
                       device the context is made on, which becomes its member;
                       else must be 0 (a host-only context has one member, the
                       host; refused by name otherwise) */
};

/** ``eg_ctx_info.platform``: the array framework's platform word for the
 * arrays of a context. A backend has three words, each fixed by another party:
 * this one by the framework, its library name (``eg_library_info.name``) by
 * the backend's manifest, its target key by the unit meta. */
#define EG_PLATFORM_HOST "cpu"  /**< a host-only context */
#define EG_PLATFORM_CUDA "CUDA" /**< a context on a CUDA device */

/** OUTPUT of ``eg_ctx_info``. */
struct eg_ctx_info {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t abi_major; /**< EG_DOOR_VERSION_MAJOR of the library that made the
                           context */
    int32_t device;          /**< the driver ordinal of the device this context was made on; -1 host only */
    int32_t reserved0;  /**< reserved: written 0 */
    uint64_t capabilities;   /**< EG_CAP_* */
    int32_t host_threads;    /**< threads a host launch of this context uses now */
    int32_t device_type; /**< DLPack device type of ``device``: kDLCPU (1) when
                            host only */
    int64_t stream;          /**< the DLPack stream code a producer must order against
                                  (``__dlpack__(stream=)``); -1 when host only */
    int32_t weight_vendor;   /**< the class key the dispatch weights were looked up by: host, 1 Intel / 2 AMD / 0 other (CPUID vendor), 0 also when the host has no CPUID class (not x86, or CPUID unreadable); device, 0 */
    int32_t weight_family;   /**< host: the CPUID display family (read for any x86 vendor), 0 with no CPUID class; device: the compute capability major */
    int32_t weight_model;    /**< host: the CPUID display model, 0 with no CPUID class (vendor, family and model all 0: no class key, the built-in row); device: the compute capability minor */
    int32_t weight_row;      /**< the index of the EG_WEIGHT_ROWS row taken, -1 for the built-in row of the target (no row of that class) */
    int32_t member;          /**< the id of this context's member: the value ``eg_plane_desc.device`` takes for a plane on it */
    int32_t reserved1;  /**< reserved: written 0 */
    const char* platform; /**< EG_PLATFORM_CUDA for a device context,
                             EG_PLATFORM_HOST for a host-only one; a constant
                             string, never NULL, never freed by the caller */
};

/** OUTPUT of ``eg_library_info``. */
struct eg_library_info {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t abi_major;            /**< the door major this library implements
                                      (EG_DOOR_VERSION_MAJOR; the value ``eg_ctx_info``
                                      reports) */
    int32_t device_type;           /**< DLPack device type of the arrays the library's device member serves: kDLCUDA (2) with the device group,
                                        kDLCPU (1) for a host-only library */
    int32_t reserved0;  /**< reserved: written 0 */
    const char* name;              /**< what the library calls itself, a constant UTF-8 string: "cuda" with the device group, "cpu" without;
                                        never NULL, never freed by the caller */
};

/** ``eg_plan_desc.flags``: split the range evenly into ``n_partitions`` parts (``part_base`` and ``part_count`` NULL):
 *  the first ``range % n_partitions`` parts take one more, a range shorter than the parts leaves the last ones empty.
 *  For a unit that reduces over samples in rows the parts are cut on whole rows (the range is counted in rows), so the
 *  split is one the plan accepts and the reduced value is that of the uncut run. */
#define EG_PLAN_SPLIT_EVENLY (1u << 0)

/** INPUT to ``eg_plan_new``. The range the partitions cut is the samples [0, n_samples); for a thread-box unit it is
 *  its threads, [0, ceil(n_samples / (t * stride)) * stride), so a partition counts threads and never splits a box.
 *  A unit that reads an index set or a prefix count takes ONE partition, whose [base, base + count) are POSITIONS of
 *  the set (the first entries of its map, or the first samples of a prefix); a launch runs those below the live count. */
struct eg_plan_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;               /**< EG_PLAN_SPLIT_EVENLY or 0 */
    eg_unit* unit;                /**< the source unit; its stages ride in its meta */
    eg_structure structure;  /**< how the plan runs, EG_STRUCTURE_* */
    eg_reduce_policy policy;      /**< order of the unit's sums over samples */
    int64_t n_samples;            /**< 0 up to what the unit's holders count, else BAD_REQUEST naming the holder. A device structure counts up to
                                       2^32 - 1. A host structure keeps sample indices in 64 bits, so a unit of 8-byte addresses whose index map is
                                       64-bit runs over any count; a unit of 4-byte addresses (its address type and its NSAMPLES uniform are
                                       uint32) or with a uint32 finished counter is limited to 2^32 - 1, and one with an active map,
                                       a 32-bit index map, a KEY group, a segmented group or a cell that takes a position (int32 sample indices) to
                                       2^31 - 1 */
    int64_t n_partitions;         /**< 0: one partition, the whole range; with EG_PLAN_SPLIT_EVENLY the number of parts (>= 1) */
    const int64_t* part_base;     /**< n_partitions entries, else NULL (always NULL with EG_PLAN_SPLIT_EVENLY) */
    const int64_t* part_count;    /**< n_partitions entries, else NULL (always NULL with EG_PLAN_SPLIT_EVENLY). Partitions that leave part of
                                       [0, n_samples) out are refused BAD_REQUEST for a split unit one of whose stages reads every sample (a team,
                                       a stage over the run or the keys, a cell, a scratch plane shared across samples) */
};

/** How a uniform's number is stated: a whole number, a real number, or a bool.
 */
typedef int32_t eg_value_kind;
#define EG_VALUE_INT 0  /**< the number is ``eg_value.i`` */
#define EG_VALUE_REAL 1 /**< the number is ``eg_value.r`` */
#define EG_VALUE_BOOL 2 /**< ``eg_value.i`` is 0 or 1 */

/** One uniform's number as the caller holds it; the door converts it once to
 * the slot's wire type. */
typedef union eg_value {
    int64_t i;  /**< the number for EG_VALUE_INT and EG_VALUE_BOOL */
    double r;  /**< the number for EG_VALUE_REAL */
} eg_value;

/** INPUT to ``eg_bind`` and ``eg_reverse``: planes and uniforms by SLOT, the
 *  index in the unit meta's slot table (the caller resolves names to slots).
 *  A uniform is given as a kind and a number and converts to the slot's wire
 *  type (int32, uint32, int64, float32, float64, emulated real, bool) exactly,
 *  or is refused naming the unit, the slot and the reason:
 *    - an integer slot takes INT in its range, a whole finite REAL in its
 *      range, and BOOL as 0 or 1;
 *    - a float slot takes INT that converts back to itself, REAL as is (a
 *      float32 slot rounds to nearest and refuses a finite value past its
 *      range), and refuses NaN, infinities and BOOL;
 *    - an emulated slot takes INT exact in float64 and REAL the precision
 *      holds (eg_emulated_pack's rule), and refuses BOOL;
 *    - a bool slot takes INT and BOOL 0 or 1, and refuses REAL.
 *  A kind other than the three, a uniform array that is NULL with
 *  ``n_uniforms > 0``, a slot named twice, and a slot that is a plane are
 *  refused by name. A call that fails changes nothing. ``eg_reverse`` takes no
 *  uniforms in its seeds or gradients. */
struct eg_bind_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags; /**< none defined: must be 0 */
    int32_t n_planes;  /**< entries of ``plane_slots`` and ``planes`` */
    int32_t n_uniforms;  /**< entries of ``uniform_slots``, ``uniform_kinds`` and ``uniform_values`` */
    const int32_t* plane_slots; /**< n_planes slot indices */
    eg_plane* const* planes; /**< n_planes planes (eagle takes a reference) */
    const int32_t* uniform_slots;       /**< n_uniforms slot indices */
    const eg_value_kind* uniform_kinds; /**< n_uniforms kinds */
    const eg_value* uniform_values;     /**< n_uniforms numbers */
};

/** Runner flags. */
#define EG_RUN_RECORD (1u << 0)  /**< record each run for ``eg_reverse`` */
#define EG_RUN_REORDER (1u << 1) /**< reorder the bound planes at ``reorder_theta`` */
/** Count the slot fill of the persistent entry (``eg_run_report.slot_fill``). Legal for a runner over DEVICE plans of a unit with automatic
 *  steps (not recorded); another runner is refused at ``eg_runner_new`` by name (a host runner NOT_WRITTEN, a fixed-step device runner
 *  BAD_REQUEST). The door passes the entry a two-cell ``unsigned long long`` array ``util`` (zeroed before each run): the entry adds the
 *  lane-steps it ran to ``util[0]`` and the slots it offered to ``util[1]``, 32 lanes times the chunk length for each chunk head a warp ran
 *  with at least one live lane, so a lane masked after its sample ended counts as an empty slot. A run that does not launch the persistent
 *  entry (a batch the door runs as one fused launch) leaves EG_REPORT_SLOT_FILL clear. Without the flag the entry gets no ``util``. */
#define EG_RUN_SLOT_FILL (1u << 2)

/** One per-step graph of a runner (``eg_runner_desc.step_graphs``). */
struct eg_step_graph {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    int32_t before_plan;     /**< the index of the plan it runs ahead of, 0 .. n_plans; n_plans: after the last plan. Graphs sharing a position run in array order */
    eg_graph* graph;         /**< the graph to run once per step */
};

/** INPUT to ``eg_runner_new``. */
struct eg_runner_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;                     /**< EG_RUN_* */
    int32_t n_plans;                    /**< plans of one step, launched in order */
    int32_t n_derived;  /**< entries of ``derived_roles`` and ``derived_units`` */
    eg_plan* const* plans;              /**< bound plans; the first carries the finish mask */
    const eg_derived_role* derived_roles;  /**< n_derived roles, one per entry of ``derived_units`` */
    eg_unit* const* derived_units;      /**< what EG_RUN_RECORD / EG_EVENTS_REFINE need */
    int64_t max_steps;                  /**< a compacting run stops after ceil(max_steps / every) cadences of ``every`` steps, a
                                             non-compacting K-step run after ceil(max_steps / K) launches, so a sample may take up
                                             to the next whole cadence or launch; an AUTO run cuts its last launch so no sample
                                             exceeds max_steps. The report's steps counts steps launched (a sample finished
                                             inside a launch does not advance it). */
    int64_t every;                      /**< compaction cadence in steps; 0: the runner's choice */
    int64_t window;                     /**< record window; 0: clamp(ceil(sqrt(max_steps)), 16, 1024); -1: every step */
    uint64_t memory_budget;             /**< bytes for the record; 0: half the free memory */
    double reorder_theta;               /**< read only with EG_RUN_REORDER */
    eg_steps_reverse
        steps_reverse; /**< PER_STEP, FUSED (needs EG_RUN_RECORD, the K-step vjp
                          and window K) or AUTO: a record of a K-step unit
                          (finish.steps K > 1, window 0 or K, events STEP) takes
                          the row of the unit's table for this target
                          (the steps_reverse table of the record of the runner's
                          own key) nearest (state
                          width, K) by log2 distance, ties to the smaller
                          (width, K, lo, hi); FUSED when the run's regime (n, or
                          n / (SMs * resident threads per SM) for a per-resident
                          table) lies in the row, and the window becomes K. Any
                          other AUTO, and a unit with no table or no rows, is
                          PER_STEP. A table that is per-resident on a runner
                          whose device cannot state its SM count and resident
                          threads is BAD_REQUEST. AUTO takes the derived units
                          of FUSED; the K-step vjp is left unused when PER_STEP
                          is chosen */
    eg_events events;  /**< how a stopping sample is treated, EG_EVENTS_* */
    eg_no_event on_no_event;  /**< with EG_EVENTS_REFINE: what a sample with no crossing in its stop step does, EG_NO_EVENT_* */
    int32_t reserved0;  /**< reserved: 0 on input, written 0 on output */
    const struct eg_step_graph*
        step_graphs; /**< per-step work, or NULL with n_step_graphs 0: graphs,
                   each recorded on the runner's own side (a host graph for a
                   host runner, a device graph for a device one), that run once
                   per step on every launch, on the planes they were recorded
                   over, in the order of the array, each ahead of the plan its
                   ``before_plan`` names (see eg_step_graph); the positions must
                   not decrease along the array, so the array is the step's
                   order. Each graph follows the rules below. A graph may hold
                   launches, copies, reduces, transforms, products, forks and,
                   on the host, conditionals; never a run of a runner (a device
                   graph with a conditional is NOT_WRITTEN:
                   cudaGraphAddChildGraphNode of a graph holding a conditional
                   node into the loop's own conditional body answers
                   cudaErrorNotSupported, 801 "operation not supported",
                   measured on a CUDA 12.6 runtime over a 560 driver). Each plan
                   must advance exactly one step per launch (finish steps 1): a
                   unit that advances K > 1 steps per launch, or an automatic
                   count, is BAD_REQUEST. On the host a graph is replayed within
                   each launch at its position, with an active set within each
                   of the ``every`` launches between compactions, over all
                   samples, not the live prefix, and stops with the plans when
                   every sample finished. On a device it is captured into the
                   loop as a child graph of the loop body, between the plans'
                   launches at its position, so it runs wherever the plans do:
                   for each launch of every whole interval the loop runs, the
                   last one included even when the batch finished inside it and
                   a plan of it rebound after the first run makes the loop
                   capture again at the next run; a device graph holding host
                   nodes is BAD_REQUEST. The runner holds a reference to each
                   graph, released at eg_runner_free: eg_graph_free drops the
                   caller's reference and the graph lives until its last runner
                   is freed. BAD_REQUEST too: a graph of another context or
                   side, a graph ended with EG_RECORD_DIFF, and, with
                   EG_RUN_REORDER, a per-sample plane only the graph touches
                   (the reorder moves the plans' planes, not it). A runner with
                   EG_RUN_RECORD takes a graph only if it was ended with
                   EG_RECORD_DIFF (BAD_REQUEST otherwise): the graph is then
                   reversed per step, and every ``before_plan`` must be 0
                   (BAD_REQUEST by name: put the node before the plan), as for a
                   runner with events REFINE. A plain runner takes either kind.
                   Recorded, the forward is unchanged and the tape stores
                   nothing new: eg_reverse recomputes each checkpoint window
                   twice, once in the caller's sample order over the caller's
                   planes (the graph's DIFF snapshots, its planes and the
                   carried planes kept for every step of the window; the planes
                   are put back at the end) and once in the usual columns, and
                   at every global step, after the plans' vjp, reverses the
                   graphs, last of the array first, each over ALL n samples at
                   once with that step's snapshots: a carried state the graph
                   overwrites has its adjoint replaced by what flows to it
                   through the graph's reads, one it only reads has that added;
                   planes of the graph that are no carried state have no
                   adjoint. A graph may mix samples, so with a step graph the
                   reverse is one chunk of all n samples whatever the memory
                   budget; the memory is the window checkpoints, that chunk and,
                   per step of a window, the graph's snapshots and planes. A
                   plane the graph reads that takes a gradient in the run (a
                   per-sample read) gets the graph's share added to it. With
                   EG_RUN_REORDER the recompute repeats the forward's reorders
                   (the permutation and span are kept per checkpoint) and each
                   step's adjoints are carried in that step's layout.
                   NOT_WRITTEN by name: a graph that overwrites a plane the run
                   takes a gradient of, such a plane that does not hold one
                   value per sample and row, such a plane with EG_RUN_REORDER,
                   and EG_RUN_REORDER on a device. The reverse of each step
                   counts as one pass in eg_runner_figures.reverse_passes, and a
                   step graph adjoint fed by a cross-sample scatter-add clears
                   reverse_bitwise. The device reverse runs the graphs' reverse
                   per step, host driven, between the vjp launches. */
    int32_t n_step_graphs;              /**< entries of step_graphs */
    int32_t reserved1;  /**< reserved: 0 on input, written 0 on output */
};

/** Report flags. */
#define EG_REPORT_DONE (1u << 0)        /**< finished == n */
#define EG_REPORT_EXACT_STEPS (1u << 1) /**< ``steps`` is exact */
#define EG_REPORT_SLOT_FILL (1u << 4)   /**< ``slot_fill`` is set: the run launched the persistent entry under EG_RUN_SLOT_FILL */
#define EG_REPORT_DISPATCH                                                     \
    (1u << 5) /**< the run decided an AUTO dispatch group, or found it         \
                 unpriced: ``dispatch_policy``, ``dispatch_gain``,             \
                 ``dispatch_mix``, ``dispatch_entries`` and                    \
                 ``dispatch_leaves`` are set (all 0 but the policy for an      \
                 unpriced group) */

/** The policy an AUTO dispatch group runs under (``eg_run_report.dispatch_policy``). */
#define EG_DISPATCH_POLICY_SWITCH 0     /**< the fused unit: every sample takes its branch inside one launch */
#define EG_DISPATCH_POLICY_SEGMENTED 1  /**< the samples sorted by branch, one launch per branch */
#define EG_DISPATCH_POLICY_UNPRICED 2   /**< a branch is EG_BRANCH_UNPRICED: the fused unit ran and the group was not looked at; the gain,
                                             mix, entries and leaves read 0 and no sort was made */

/** Bins of ``eg_run_report.launches_by_k``: bin i counts the launches that advanced k steps with 2^i <= k < 2^(i+1), i = 0..31; a k of 2^32 or
 *  more is in bin 31. A fixed-step runner puts all its launches in the bin of its steps per launch (per compaction interval with an active set);
 *  an automatic runner puts each launch in the bin of the steps it took (the last launch is cut to the steps left, so it need not be a power of two). */
#define EG_K_BINS 32

/** The branches an AUTO dispatch group may have, and the length of ``eg_run_report.dispatch_mix``. */
#define EG_DISPATCH_MAX_BRANCHES 16

/** OUTPUT of ``eg_run``. */
struct eg_run_report {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< EG_REPORT_* */
    eg_run_mode mode;  /**< the launch shape the run took, EG_MODE_* */
    int32_t reserved0;  /**< reserved: written 0 */
    int64_t n;               /**< samples */
    int64_t finished;        /**< samples whose mask is set at the end */
    int64_t launches;        /**< loop iterations */
    int64_t steps;           /**< steps the loop ran */
    int64_t compactions;  /**< times the active set was compacted */
    int64_t reorders;  /**< times the bound planes were reordered */
    int64_t mapped;          /**< samples launched over, summed over launches */
    double build_s;          /**< one-time capture wall; 0 on host */
    double slot_fill;        /**< with EG_REPORT_SLOT_FILL only: lane-steps run over slots offered, (0, 1] (0 when no slot was offered) */
    int32_t dispatch_policy; /**< with EG_REPORT_DISPATCH: the policy in force
                                at the end, EG_DISPATCH_POLICY_* */
    int32_t reserved1;  /**< reserved: written 0 */
    double dispatch_gain;    /**< with EG_REPORT_DISPATCH: the predicted gain of
                                splitting at the last look only; above 1 the split
                                wins */
    int64_t class_sorts;     /**< sorts of the samples by branch a segmented run made (``class_sorts``); 0 for a run that never ran segmented */
    int64_t launches_by_k[EG_K_BINS]; /**< launches by steps per launch, see EG_K_BINS (``launches_by_k``); they sum to ``launches`` */
    int64_t
        dispatch_mix[EG_DISPATCH_MAX_BRANCHES]; /**< with EG_REPORT_DISPATCH:
                                                   the samples live in each
                                                   branch of the group at the
                                                   last look only, 0 past the
                                                   group's branches */
    int64_t dispatch_entries; /**< with EG_REPORT_DISPATCH: the looks of the run
                                 that changed the policy into the split form
                                 (EG_DISPATCH_POLICY_SEGMENTED); the look at
                                 step 0 counts when it enters */
    int64_t dispatch_leaves;  /**< with EG_REPORT_DISPATCH: the looks of the run
                                 that changed the policy out of the split form; a
                                 run that never left reads 0 */
};

/** OUTPUT of ``eg_runner_figures``. ``block``, ``chunk`` and ``grid`` are -1 where the runner has no such launch. */
struct eg_runner_figures {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< none defined */
    eg_run_mode mode;        /**< EG_MODE_HOST for a host runner; a device runner's mode as in ``eg_run_report`` */
    int32_t block;           /**< threads per block of the launch the runner's unit made */
    int32_t chunk;           /**< PERSIST only: steps one persistent thread takes per sample claim */
    eg_steps_reverse steps_reverse; /**< PER_STEP or FUSED: the reverse mode of a recorded runner (steps_reverse AUTO resolved
                                         at eg_runner_new); PER_STEP for a runner without EG_RUN_RECORD */
    int64_t grid;            /**< blocks of that launch */
    int32_t reverse_passes;  /**< the memory passes of the last ``eg_reverse`` of this runner, a step graph's reverse of each step counted as one more; 0 before one */
    int32_t reverse_bitwise; /**< 1 once an ``eg_reverse`` ran: its sums over samples are the canonical compensated pair, bitwise (0 when a step graph's reverse wrote an adjoint a cross-sample scatter-add feeds); 0 before one */
    /* the launch policy's figures; -1 (-1.0) where the runner has none */
    int32_t go;              /**< steps AUTO on the host, after a run: 1 if the policy would launch again, else 0; -1 otherwise (``go``) */
    int32_t reserved1;  /**< reserved: written 0 */
    double fill;             /**< PERSIST only: the step fill the persist launch was sized for (``fill``) */
    double rate;             /**< steps AUTO on the host: the finishing-rate weight of a compaction the band read (``rate``) */
    int64_t k;               /**< steps AUTO on the host, after a run: the band's steps for the next launch (``k``) */
    int64_t every;           /**< steps between two compactions of an active set; else the steps one launch advances; -1 for an automatic count without one */
    int64_t finished_at_launch; /**< steps AUTO on the host, after a run: the finished count the band last read (``finished_at_launch``) */
    int64_t steps_done;      /**< steps AUTO on the host, after a run: the steps launched so far (``steps_done``) */
    int64_t max_steps;       /**< steps AUTO on the host, after a run: the runner's step budget (``max_steps``) */
};

/** Entry flags. */
#define EG_ENTRY_DEVICE (1u << 0)  /**< the plan has a device function: its figures are set */
#define EG_ENTRY_PERSIST (1u << 1) /**< the image has a persist entry: ``persist_*`` are set */
#define EG_ENTRY_CHECKED (1u << 3) /**< the plan's unit is checked (``eg_unit_meta.fault_slot``): its launches, replays and runs read the fault cell back */
#define EG_ENTRY_GEMM (1u << 2)    /**< a gemm unit the door routes: ``eg_launch`` queues its cuBLAS products, not the
                                        device function (EG_ENTRY_DEVICE is clear and every figure 0). Set only for
                                        a DEVICE plan of one partition with no index or active set, cells or
                                        companions (eg_unit_meta.h, gemm units); any other DEVICE plan of a gemm unit
                                        launches its own kernel. */

/**
 * OUTPUT of ``eg_plan_entry_figures``: what the driver reports for the plan's
 * device function when its unit is loaded. Fields of an entry the plan does
 * not have are 0 and their flag is clear. The text size of an entry is not
 * reported: the driver does not state it.
 */
struct eg_entry_figures {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< EG_ENTRY_* */
    int32_t regs;            /**< registers per thread of the device function */
    int32_t max_threads;     /**< most threads per block of the device function */
    int32_t persist_regs;    /**< registers per thread, persist entry */
    int32_t persist_max_threads; /**< most threads per block, persist entry */
    int32_t local_bytes;     /**< local memory per thread of the device function (spills and stack) */
    int32_t shared_bytes;    /**< static shared memory per block of the device function */
    int32_t const_bytes;     /**< constant memory of the device function */
    int32_t reserved0;  /**< reserved: written 0 */
};

/** OUTPUT of ``eg_plan_counters``. */
struct eg_plan_counters {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< none defined: 0 */
    int64_t finished;        /**< the finished counter's value, -1 when the unit has none */
    int64_t steps;           /**< the steps word's value, -1 when the unit has none */
};

/** Reduce flags. */
#define EG_REDUCE_PAIR (1u << 0) /**< write the (sum, compensation) pair */

/** INPUT to ``eg_reduce``: ``in`` is (columns, n) samples-last; ``out`` holds
 * columns.
 *  ``index`` (write; int32, ``columns`` elements; NULL: no position) receives
 * the index of the winning sample of each column and is legal for
 * EG_REDUCE_MIN and EG_REDUCE_MAX only. Min and max then fold pairs (value,
 * index): the smaller (larger) value wins, equal values go to the lower index,
 * and a NaN is never a candidate. A column whose elements are all NaN has
 * position ``n`` (no sample)
 *  and its value is NaN, as the reduction without ``index`` returns there. The
 * result does not depend on the thread count. */
struct eg_reduce_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< EG_REDUCE_PAIR */
    eg_plane* in;  /**< the plane folded, (columns, n) samples-last */
    eg_plane* out;  /**< the result, one element per column */
    eg_plane* comp;          /**< compensation companion, or NULL */
    eg_reduce_op op;  /**< how the samples are folded, EG_REDUCE_* */
    eg_reduce_policy policy;  /**< the order of a sum, EG_REDUCE_COMPENSATED or EG_REDUCE_FIXED */
    eg_plane* index;         /**< the index of the winning sample per column (int32), or NULL */
};

/** What ``eg_scan`` folds: the running sum, minimum or maximum. */
typedef int32_t eg_scan_op;
#define EG_SCAN_SUM 0 /**< running sum */
#define EG_SCAN_MIN 1 /**< running minimum */
#define EG_SCAN_MAX 2 /**< running maximum */

/** Scan flags. */
#define EG_SCAN_EXCLUSIVE (1u << 0) /**< ``out[i]`` folds ``in[0..i-1]``; ``out[0]`` is the identity of ``op`` */

/** INPUT to ``eg_scan``: ``in`` and ``out`` are two distinct planes of one
 * run-time axis, one scalar type and one extent.
 *  ``index`` (write; int32 of the same extent; NULL: no winner) receives the
 * running winner of a minimum or maximum scan:
 *  ``index[i]`` is the lowest index among the winners of ``in[0..i]`` (of
 * ``in[0..i-1]`` when exclusive), the pairs (value, index) folded as
 * ``eg_reduce_desc.index`` folds them, a NaN never a candidate. A prefix with
 * no candidate (the first sample of an exclusive scan, or a prefix of nothing
 * but NaN) has the sample count ``n``, the value a reduce gives for no sample. It is
 * legal for EG_SCAN_MIN and EG_SCAN_MAX only, and does not depend on the thread
 * count. */
struct eg_scan_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< EG_SCAN_EXCLUSIVE */
    eg_plane* in;  /**< the plane scanned */
    eg_plane* out;  /**< the running fold of ``in``, same extent */
    eg_scan_op op;  /**< what is folded, EG_SCAN_* */
    int32_t reserved0;  /**< reserved: 0 on input, written 0 on output */
    eg_plane* index; /**< the running winner's index (int32), or NULL */
};

/** INPUT to ``eg_compact``: ``keep`` is a bool plane of n bytes, ``kept`` n 32-bit indices (int32 or uint32), ``count`` a
 *  one-element uint32 plane. */
struct eg_compact_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< none defined: 0 */
    eg_plane* keep;  /**< a bool plane of n bytes: the samples to keep */
    eg_plane* kept;  /**< receives the indices of the kept samples, in order (int32 or uint32) */
    eg_plane* count;  /**< receives the number of kept samples (one uint32 element) */
};

/** INPUT to ``eg_order_by_key``: ``keys`` is an integer plane of n samples (8 to
 * 64 bits), ``order`` n 32-bit indices (int32 or uint32), ``starts`` ``bound +
 * 1`` 32-bit indices of the same type as ``order``. */
struct eg_order_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags; /**< none defined: 0 */
    eg_plane* keys;  /**< an integer plane of n samples, each key in [0, ``bound``) */
    eg_plane* order;  /**< receives the stable sort permutation: n 32-bit indices */
    eg_plane* starts;  /**< receives where each key's run begins in ``order``: ``bound`` + 1 indices of the type of ``order`` */
    int64_t bound; /**< K: every key lies in [0, K) */
};

/** INPUT to ``eg_reorder``: ``planes`` holds ``n_planes`` (1 or more) planes
 * whose last axis, the samples, has extent n; a plane of a vector value,
 * (rows..., n) samples-last, moves every row by the same order. ``order`` is an
 * int32 or uint32 plane of n indices. */
struct eg_reorder_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags; /**< none defined: 0 */
    uint32_t n_planes;  /**< entries of ``planes``, 1 or more */
    uint32_t reserved0;  /**< reserved: 0 on input, written 0 on output */
    eg_plane* const* planes;  /**< the planes moved in place, each by the same ``order`` */
    eg_plane* order;  /**< the permutation: n 32-bit indices; afterwards ``p[j]`` holds what ``p[order[j]]`` held */
};

/** ``eg_cond_desc.flags``: IF, IF_ELSE and WHILE test the cell for zero instead of non-zero. SWITCH refuses it. */
#define EG_COND_NEGATE (1u << 0)

/** INPUT to ``eg_record_cond_begin``. The test reads ``cell[cell_index]`` and,
 * when ``baseline`` is set, ``baseline[baseline_index]`` (both at replay time):
 * IF, IF_ELSE and WHILE take the arm when ``cell[cell_index] !=
 * baseline[baseline_index]`` (``!= 0`` with no baseline), or when they are
 * equal under EG_COND_NEGATE. SWITCH takes ``cell[cell_index]`` as the arm
 * index and refuses a baseline. ``counter``, ``limit`` and ``brk`` are for
 * WHILE only: another kind refuses a non-NULL one by name.
 *
 *  A WHILE tests, before each iteration and in this order: the iteration count
 * is below ``max_iters`` (when it is not 0), below
 *  ``limit[limit_index]`` (when ``limit`` is set, read at replay time), and the
 * cell test above (when ``cell`` is set). After an iteration that left
 * ``brk[brk_index]`` non-zero it stops. A WHILE with none of ``cell``,
 * ``limit`` and ``brk`` is refused: a loop needs one of them to stop.
 * ``counter``, ``limit`` and ``brk`` are planes like any other of the
 * recording: a ``counter`` is written, a ``limit`` read, a ``brk`` read and
 * written by the loop, and the graph description and its hazard edges say so.
 *
 *  A break from the middle of a body needs no member: record a write of ``brk``
 * (a launch that sets it from a cell), then the rest of the body inside an IF
 * arm on ``brk`` with EG_COND_NEGATE (arms nest in WHILE bodies); the loop
 * stops after that iteration.
 *
 *  A recording made with EG_RECORD_DIFF takes a WHILE with a ``counter`` and a
 * ``limit`` (the reverse follows the forward's iteration count and writes the
 * counter for each iteration it rebuilds, restoring the final count; only an
 * outermost loop's counter) and refuses one holding a ``brk``, by name. */
struct eg_cond_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< EG_COND_NEGATE, or 0 */
    eg_cond_kind kind;  /**< EG_COND_* */
    int32_t n_arms;          /**< SWITCH only: arm count */
    eg_plane* cell;          /**< a one-dimensional int32 or uint32 plane (a mask reduction or a kernel writes uint32): truth, or the arm index;
                                  NULL only for a WHILE that has a ``limit`` or a ``brk`` */
    int64_t max_iters;       /**< WHILE only: the loop stops without error after this many iterations; 0: no cap. Another kind refuses
                                  a nonzero value. */
    int64_t cell_index;      /**< the element of ``cell`` the test reads: 0 or more, below its length */
    eg_plane* baseline;      /**< NULL: compare with 0; else a plane of the dtype of ``cell`` (IF, IF_ELSE, WHILE only) */
    int64_t baseline_index;  /**< the element of ``baseline`` read; ignored without a baseline */
    eg_plane* counter;       /**< WHILE only: NULL, or a one-cell uint32 plane. The loop writes 0 when it is entered, the iteration index
                                  during each iteration (a body launch may read it) and the number of completed iterations when it ends. */
    eg_plane* limit;         /**< WHILE only: NULL, or a uint32 plane: the loop also stops when its iteration count reaches ``limit[limit_index]`` */
    int64_t limit_index;     /**< the element of ``limit`` read; ignored without a limit */
    eg_plane* brk;           /**< WHILE only: NULL, or a uint32 plane: the loop sets ``brk[brk_index]`` to 0 when it is entered and stops
                                  after any iteration that leaves it non-zero */
    int64_t brk_index;       /**< the element of ``brk`` the loop zeroes and reads; ignored without a brk */
};

/** OUTPUT of ``eg_device_props`` (device group): the driver's raw facts of one device and the roofline figures derived
 *  from them (peak rates and ridge points: the figures the dispatch rule reads). */
struct eg_device_props {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    int32_t cc_major;      /**< compute capability, major */
    int32_t cc_minor;      /**< compute capability, minor */
    int32_t sm_count;      /**< multiprocessors */
    int32_t warp_size;     /**< threads per warp */
    int32_t regs_per_sm;   /**< 32-bit registers per multiprocessor */
    int32_t regs_per_block; /**< 32-bit registers per block */
    int32_t reserved0;  /**< reserved: written 0 */
    int64_t shared_mem_per_block; /**< bytes of shared memory per block */
    int64_t shared_mem_per_sm; /**< bytes of shared memory per multiprocessor */
    char name[256];                          /**< the driver's device name, NUL-terminated */
    int32_t clock_rate_khz;                  /**< core clock */
    int32_t memory_clock_rate_khz;  /**< memory clock */
    int32_t memory_bus_width_bits;  /**< memory bus width */
    int32_t reserved1;  /**< reserved: written 0 */
    double peak_bytes_per_s;                 /**< 2 x memory clock (Hz) x bus width (bytes) */
    double peak_flops_sp; /**< SMs x clock (Hz) x FMA lanes per SM x 2 */
    double peak_flops_dp; /**< peak_flops_sp / fp64_ratio */
    double fp64_ratio;                       /**< single- to double-precision throughput, by compute capability */
    double ridge_flops_per_byte_sp;          /**< peak_flops_sp / peak_bytes_per_s (0 when no bandwidth is known) */
    double ridge_flops_per_byte_dp;  /**< peak_flops_dp / peak_bytes_per_s (0 when no bandwidth is known) */
};

/* ======================================================================== */
/* HOST GROUP                                                               */
/* ======================================================================== */

/* ---- context ------------------------------------------------------------- */

/**
 * Make a context. On any refusal a context is still made (when memory allows)
 * so its reason can be read with ``eg_error``; every other call on it then
 * returns the same status. ``*out`` is NULL only on EG_FAULT out of memory.
 * Status: OK; BAD_REQUEST (other ABI major, unknown flag, another
 * ``struct_size``,
 * ``device`` != 0 without EG_CTX_DEVICE, a negative ordinal, on a library with
 * the device group a context without EG_CTX_DEVICE: "a host-only context is the
 * cpu backend's"); NOT_WRITTEN (EG_CTX_DEVICE, no device backend built);
 * BAD_REQUEST also for EG_CTX_DEVICE with "no CUDA driver could be opened" or
 * "the driver sees 0 device(s)"; FAULT (a driver that failed after it opened).
 */
eg_status eg_ctx_new(const struct eg_ctx_settings* settings, eg_ctx** out);

/** Free a context and every handle still made from it. NULL-safe. In a
 *  forked child frees host memory only. With DLPack exports outstanding
 *  (eg_plane_dlpack) the context is only CLOSED: every later call on it except
 *  ``eg_error`` is refused BAD_REQUEST "the context is closed", and everything
 *  is freed when the last export's deleter runs, on the thread that runs it.
 *  The context pointer is not used again after eg_ctx_free. Status: OK. */
eg_status eg_ctx_free(eg_ctx* ctx);

/**
 * The reason of the calling thread's last non-OK status on ``ctx``, UTF-8, two-call protocol:
 * ``*len`` gets the byte count without the terminator; with ``cap > len``
 * the text and a terminator are written. The reason stays until the next
 * non-OK call of this thread on ``ctx``; a refusal of ``eg_error`` itself never
 * overwrites it. With no reason stored for this thread,
 * ``*len`` is 0. The ONE function that reads a reason.
 * Status: OK; BAD_REQUEST (ctx NULL, or 0 < cap <= len).
 */
eg_status eg_error(eg_ctx* ctx, char* buf, size_t cap, size_t* len);

/**
 * What this context is: its door major, capabilities, host threads in effect,
 * device, the DLPack stream code producers must order against, and the
 * platform word of the library that made it.
 * Status: OK; BAD_REQUEST.
 */
eg_status eg_ctx_info(eg_ctx* ctx, struct eg_ctx_info* out);

/**
 * What this library is, answered without a context: the door version it
 * implements, the DLPack device type of the arrays its device member serves,
 * and its name. A caller that has not made a context (one choosing among
 * several backend libraries) reads them here; ``eg_ctx_info`` reports the same
 * version.
 * ``out`` is an OUTPUT struct (RULES above). There is no context to keep a
 * reason in: a refusal is the status alone. Status: OK; BAD_REQUEST (``out``
 * NULL, or of another ``struct_size``).
 */
eg_status eg_library_info(struct eg_library_info* out);

/**
 * Cap this context's host launches at ``threads`` (0: the default budget:
 * ``OMP_NUM_THREADS`` read once, else the physical cores the process may run
 * on, capped by the cgroup quota). Affects this context only.
 * Status: OK; BAD_REQUEST (threads < 0).
 */
eg_status eg_host_threads(eg_ctx* ctx, int32_t threads);

/* ---- units --------------------------------------------------------------- */

/**
 * Load the unit ``desc->unit`` (name + digest) from the library at
 * ``desc->path``. Eagle opens the library, calls EG_UNIT_LIBRARY_META_SYMBOL,
 * finds the unit whose name AND digest match, checks the meta tree, and reads
 * the unit's target record of this runtime's key (``eg_unit_meta.h``, TARGET
 * RECORDS): its entry and, on a device context only, the device image its
 * facts name. A unit with no record of that key has nothing this runtime runs
 * and is refused by name. Each stage
 * the meta names is matched by name + digest against ``desc->deps``: the
 * caller loads stage units first and passes them; eagle never searches files
 * and never calls back. No sidecar file is read. Needs no device to check.
 * Status: OK; BAD_REQUEST (no unit with that name + digest, a stage missing
 * from ``deps`` (named with its digest), meta of another schema major, meta
 * that contradicts itself); NOT_WRITTEN (a pattern, role or scalar type this
 * build lacks); FAULT (the library does not load, or lacks the symbol).
 * A library at a path this process loaded before is read again when the file
 * there is another file (device and inode); the same file loaded twice is one
 * library. CHECKED UNITS. Checked is a build fact of the unit, not a context
 * setting: a unit built with the checks of its generated code states
 * ``eg_unit_meta.fault_slot`` with the flag EG_UNIT_CHECKED, a SHARED int64
 * LOOKUP of 2 cells (slot ordinal, index); a unit built without them has no
 * flag, its ``fault_slot`` is not read, and it costs nothing. A ``fault_slot``
 * that names no slot, is not such a LOOKUP, or is a slot another record of the
 * unit owns is refused BAD_REQUEST at load; a caller that binds a plane there
 * is refused BAD_REQUEST by name (the door makes the cells, one pair per plan,
 * zero cost to the caller). The door sets both cells to -1 before each
 * ``eg_launch``, graph replay and ``eg_run`` (not each inner launch of a run:
 * the first violation wins) and reads them after, on a device after the work
 * queued on the stream. A violating sample claims cell 0 with one atomic
 * compare-and-swap from -1 to its slot ordinal and only the winner writes cell
 * 1 (the offending index), so the pair always describes one violation; which
 * violation is reported when several samples violate is unspecified. The door
 * reads cell 1 only when cell 0 is not -1, and then the call returns FAULT
 * "unit 'u': slot k ('name'): index i outside its N elements" (N: the slot's
 * plane length); a replay or run stops there. The next launch starts from
 * cleared cells. ``eg_plan_entry_figures`` reports EG_ENTRY_CHECKED for a plan
 * of a checked unit. A unit that reads a lookup set (an index map the caller
 * binds, ``eg_unit_launch.index_map_slot``) must be checked, so that an entry
 * of the map outside its plane is a FAULT by name at launch and never a read
 * past the plane; a unit with an index map and no EG_UNIT_CHECKED is refused
 * BAD_REQUEST at load.
 */
eg_status eg_unit_load(eg_ctx* ctx, const struct eg_unit_load_desc* desc, eg_unit** out);

/**
 * The slots of ``unit`` the library supplies: those ``eg_bind`` refuses by name
 * (the finished counter, the fault cell of a checked unit, the sample count, a
 * runtime axis's extent, the companion, compensation, scratch, team and
 * sorted-sample planes the door makes) and those it lets the caller leave
 * unbound (the AUTO mix counters). Two-call protocol as ``eg_plan_counters``:
 * ``*n`` always gets the count; with
 * ``cap`` 0 nothing is written; with ``0 < cap < *n`` the call is refused.
 * ``slots`` receives the slot indices in increasing order. The active set of a
 * runner is not listed: it is made only when a runner owns the plan. Status:
 * OK; BAD_REQUEST (``n`` NULL, ``slots`` NULL with ``cap`` > 0, ``cap``
 * negative or too small, a handle of another context).
 */
eg_status eg_unit_made_slots(
    eg_ctx* ctx, const eg_unit* unit, int32_t cap, int32_t* slots, int32_t* n);

/**
 * The slot table of ``unit``: the names of its slots in slot order, the index
 * a slot has in ``eg_bind`` and ``eg_unit_made_slots``. For the branch unit of
 * a SEGMENTED group it is the group's table: the planes a member makes for
 * itself (a member's scratch) have no slot in it. Two-call protocol as
 * ``eg_unit_made_slots``: ``*n`` always gets the slot count; with ``cap`` 0
 * nothing is written; with ``0 < cap < *n`` the call is refused. ``names``
 * receives NUL-terminated strings owned by the unit, valid until it is freed.
 * Status: OK; BAD_REQUEST (``n`` NULL, ``names`` NULL with ``cap`` > 0,
 * ``cap`` negative or too small, a handle of another context).
 */
eg_status eg_unit_slot_names(eg_ctx* ctx, const eg_unit* unit, int32_t cap,
    const char** names, int32_t* n);

/** Release a unit (its library stays open while a plan uses it). NULL-safe. */
eg_status eg_unit_free(eg_ctx* ctx, eg_unit* unit);

/* ---- planes -------------------------------------------------------------- */

/**
 * Take a DLPack tensor as a plane. On OK eagle owns ``tensor`` and calls its
 * deleter exactly once, when the last reference drops, which happens only
 * inside eg_plane_free, eg_bind (a replaced slot), eg_plan_free,
 * eg_runner_free or eg_ctx_free, on the calling thread. On any other status
 * the caller still owns it and no deleter runs. Writable unless the tensor's
 * READ_ONLY flag is set. The tensor stays valid until its deleter runs; with a
 * NULL deleter, until every handle that can hold the plane (plan, graph,
 * runner) or the context is freed. An export of this context
 * (``eg_plane_dlpack``) gives a new handle on the exported plane, with a
 * reference of its own and freed like any other; the export is released by
 * the call.
 * The tensor's DLPack device states the member the plane sits on; a host-only
 * context has one member, so a tensor on another (``device_id`` != 0, or a
 * device type) is refused by name ("host-only context: it has one member").
 * On a device context a kDLCUDAHost tensor (device_id 0) is page-locked host
 * memory: the plane is a host plane marked pinned, so copies to and from the
 * device are DMA and a graph's pinned-memory check holds; a host-only context
 * refuses it by name.
 * Status: OK; BAD_REQUEST (null data with nonzero size, device of another
 * context); NOT_WRITTEN (a dtype or device type eagle does not run).
 */
eg_status eg_plane_wrap(eg_ctx* ctx, struct DLManagedTensorVersioned* tensor, eg_plane** out);

/** Drop the caller's reference to a plane. NULL-safe. A graph holds the planes
 * of its nodes, those a child graph declares and its reverse buffers included,
 * until ``eg_graph_free``. */
eg_status eg_plane_free(eg_ctx* ctx, eg_plane* plane);

/** Where a plane eagle makes lives (``eg_plane_desc.kind``). */
typedef int32_t eg_mem;
#define EG_MEM_HOST 0   /**< ordinary host memory (DLPack kDLCPU) */
#define EG_MEM_PINNED 1 /**< page-locked host memory the device reads by DMA (kDLCUDAHost); device contexts only */
#define EG_MEM_DEVICE 2 /**< device memory of the context's device (kDLCUDA); device contexts only */

/** ``eg_plane_desc.flags``. */
#define EG_PLANE_ZERO (1u << 0) /**< the bytes start at zero; without it they are unspecified */

/** ``eg_plane_desc.device``: the context's default member (its only one). */
#define EG_DEVICE_DEFAULT (-1)

/** INPUT to ``eg_plane_new``. The dtype is the DLPack code and bit width a
 *  plane may carry (as ``eg_plane_wrap`` accepts): float 64/32, int 64/32/16/8,
 *  uint 128/64/32/16/8 (128 holds an emulated partial sum), bool 8, one lane. A node runs on the device of its planes: a plane
 *  states its member by ``device`` when made and by its DLPack device (type and
 *  id) when wrapped, and a node whose planes sit on two members is refused by
 *  name with ``eg_copy`` as the way. */
struct eg_plane_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< EG_PLANE_* */
    eg_mem kind;  /**< where the plane lives, EG_MEM_* */
    int32_t ndim;  /**< number of axes, >= 0 */
    uint32_t dtype_code;     /**< DLDataTypeCode: kDLInt 0, kDLUInt 1, kDLFloat 2, kDLBool 6 */
    uint32_t dtype_bits;  /**< the element width in bits */
    const int64_t* shape;    /**< ndim extents, each >= 0 (ndim 0: one element) */
    int32_t
        device; /**< the member the plane sits on: EG_DEVICE_DEFAULT or a
                   member id as ``eg_ctx_info.member`` reports it. An id the
                   context does not have is refused by name */
    int32_t reserved0;  /**< reserved: 0 on input, written 0 on output */
};

/**
 * Make a plane eagle owns, in host, pinned or device memory, through the one
 * allocator eagle uses for its own planes. ``*out`` is the caller's reference,
 * dropped by eg_plane_free like any plane's; the memory is freed when the last
 * reference drops (device and pinned memory after the work queued on the
 * context's device). Allocation is not a recorded node: a device context
 * refuses it between eg_record_begin and eg_record_end.
 * Status: OK; BAD_REQUEST (unknown ``kind`` or flag bit, ``ndim`` < 0 or
 * ``shape`` NULL with ``ndim`` > 0, a negative extent, a size that overflows,
 * a call inside a device recording, ``device`` another member than the
 * context's
 * ("host-only context: it has one member")); NOT_WRITTEN (a
 * dtype eagle does not run, PINNED or DEVICE on a host-only context); FAULT
 * (the allocation failed).
 */
eg_status eg_plane_new(eg_ctx* ctx, const struct eg_plane_desc* desc, eg_plane** out);

/**
 * Export a plane as a DLPack tensor, the inverse of eg_plane_wrap: ``*out``
 * views the plane's memory (kDLCPU, kDLCUDAHost for a pinned plane, kDLCUDA)
 * and holds a reference to it, so eg_plane_free may follow at once. The
 * consumer calls ``*out``'s deleter once when done; it may run on any thread
 * (it waits for a call in progress on the context) and the memory is freed
 * when the last reference drops. eg_ctx_free with an export unreleased closes
 * the context (see eg_ctx_free); the last export's release frees it, and the
 * exported memory stays valid until then.
 * The export itself orders nothing; a consumer waits for the writer: eg_sync
 * covers the context's own stream, the library's streams and a caller's stream
 * in scope; a caller's stream out of scope is the caller's to wait for.
 * Status: OK; BAD_REQUEST (``out`` NULL, a plane not of this context or already
 * freed by the caller).
 */
eg_status eg_plane_dlpack(eg_ctx* ctx, eg_plane* plane, struct DLManagedTensorVersioned** out);

/* ---- plans --------------------------------------------------------------- */

/**
 * A plan: the unit under one structure over fixed partitions. Eagle makes the
 * planes the caller never passes (companions, cell scratch, team scratch,
 * the finished counter) when the plan is bound.
 * Status: OK; BAD_REQUEST (partitions that
 * overlap or leave the range, the range named; EG_PLAN_SPLIT_EVENLY with arrays
 * or with n_partitions < 1); NOT_WRITTEN (DEVICE without the device group; a
 * host structure over a unit, or a stage of a split unit, that has no host
 * entry).
 */
eg_status eg_plan_new(eg_ctx* ctx, const struct eg_plan_desc* desc, eg_plan** out);

/** Free a plan and its bindings. NULL-safe. */
eg_status eg_plan_free(eg_ctx* ctx, eg_plan* plan);

/**
 * Bind planes and uniforms by slot. Later binds replace earlier ones slot by
 * slot. Shapes, dtypes, devices and write access are checked against the
 * unit meta here, once, not at launch.
 * Binding the target of a compensated sum zeroes its companion, eagle's own
 * plane, whatever it held (in place when the target's shape and dtype are
 * unchanged, else made again); the caller cannot bind a companion
 * (BAD_REQUEST). So a caller that
 * zeroes a target in place and binds that slot again restarts the residual too
 * (the old ``BoundPlan.clear``). An ordered scatter's TARGET scratch plane is
 * made again the same way, sized by the target. A bind touches only the slots
 * it names: every other slot keeps its plane and its state between launches.
 * Refused BAD_REQUEST while recording (between eg_record_begin and
 * eg_record_end): bind before recording.
 * A unit with an active set (its map and count slots) takes the caller's planes
 * there on a plan no runner owns: the map one dimension of the slot's integer
 * dtype, the count one cell (1,). A plain eg_launch then runs the positions the
 * map lists, in the order of the map and in any order, up to the count (refused
 * BAD_REQUEST by name when the count is above the map's length); each position
 * at most once is the caller's promise, which is not scanned. A plan a runner
 * owns refuses the slots, and eg_runner_new refuses a plan that holds the
 * caller's map or count. The handle a kernel receives for a PLANE_OUT slot that
 * EG_SLOT_ZEROED marks states the element count of the plane bound there,
 * whatever its rank (the target is a flat plane of its own length, which a
 * generated bounds check compares an index with), and not the sample count; the
 * cell rows eagle makes state theirs. Status: OK; BAD_REQUEST (unknown slot,
 * wrong shape/dtype/device, a plane that is not contiguous, read-only plane in
 * a written slot, an eagle-made plane passed).
 */
eg_status eg_bind(eg_ctx* ctx, eg_plan* plan, const struct eg_bind_desc* desc);

/**
 * Drop the planes of the named slots: they become unbound, and a launch of the
 * plan is refused naming the first unbound slot until they are bound again.
 * The plan handle, every other plane slot's binding and every uniform's value
 * stay; a dropped plane loses this plan's reference only. Refused BAD_REQUEST
 * by name, changing nothing: a slot out of range or named twice, a slot eagle
 * makes, a slot with no plane bound, a uniform slot (a uniform is rebound,
 * never unbound), a call while recording, and a plan a graph or a runner holds
 * (unbind it after they are freed), so no recorded graph and no runner replays
 * a slot that lost its plane. ``n_slots == 0`` is accepted and does nothing;
 * ``slots`` may then be NULL.
 */
eg_status eg_plan_unbind(
    eg_ctx* ctx, eg_plan* plan, int32_t n_slots, const int32_t* slots);

/**
 * Zero the named OUTPUT slots' bound planes in place, and what eagle owns for
 * each: its compensation companion (zeroed) and an ordered scatter's target
 * scratch plane (made again, as eg_bind does for a rebound target). On a
 * DEVICE plan the zeroing is queued on the context's stream, on a host plan it
 * is done before return. A call that fails changes nothing. ``n_slots == 0``
 * is OK and does nothing. Companions are always eagle's (a caller cannot bind
 * one), so every companion of a named target is cleared with it. Call it
 * between launches; it is not a node of a recording.
 * Status: OK; BAD_REQUEST (``n_slots`` < 0, ``slots`` NULL with ``n_slots`` > 0,
 * a slot out of range, not an output, an eagle-made plane, unbound or named
 * twice, a call while recording).
 */
eg_status eg_clear(eg_ctx* ctx, eg_plan* plan, int32_t n_slots, const int32_t* slots);

/**
 * Write ``m`` into the bound index count plane of a PREFIX set (an index
 * count slot with no map slot), in the context's stream order with no host
 * wait: on a DEVICE plan the write is queued behind the work already issued,
 * on a host plan it is done before return. ``m == 0`` is legal and runs
 * nothing; the capacity is the sample count. A lookup set's count is the
 * caller's own plane: BAD_REQUEST, bind it again. A call that fails changes
 * nothing. Call it between launches or replays, not while recording. A
 * recorded launch of an index set (host or DEVICE) reads the count plane at
 * every replay, never a copy taken at record time: the grid is the capacity,
 * the unit's own guard skips the samples at or above the count, so a replay runs
 * at the count last written, with no new recording. A replay does not check the
 * count (a plain DEVICE launch reads it back and does); a lookup set's count
 * is the caller's plane to keep within its map's entries.
 * Status: OK; BAD_REQUEST (a unit with no index count slot, a lookup set, the
 * count slot unbound, ``m`` above the sample count, a call while recording).
 */
eg_status eg_set_count(eg_ctx* ctx, eg_plan* plan, uint32_t m);

/**
 * The widths of the emulated precision: ``*cell_bytes`` gets the bytes of one
 * cell (one emulated real: an element of a REAL plane of an EMULATED unit, and
 * what eg_emulated_pack writes), ``*partial_bytes`` the bytes of one partial
 * sum (an element of an EMULATED_PARTIAL plane). A caller sizes its buffers
 * from them and never states a width of its own.
 * Status: OK; BAD_REQUEST (``cell_bytes`` or ``partial_bytes`` NULL).
 */
eg_status eg_emulated_layout(eg_ctx* ctx, uint32_t* cell_bytes, uint32_t* partial_bytes);

/**
 * Host float64 to emulated cells: cell ``i`` of ``out`` is the cell of
 * ``in[i]``, for ``n`` values, on the host, before return. ``out`` holds
 * ``out_bytes`` bytes, which must be ``n`` times ``cell_bytes``
 * (eg_emulated_layout); it needs no alignment. NaN and the infinities are
 * held, each in a cell of its own that unpacks to it; a finite value the
 * precision cannot hold stops the pack (its reason names the element and
 * carries the precision's own text), and ``out`` is then undefined. ``n == 0`` with
 * ``out_bytes == 0`` is OK and touches nothing.
 * Status: OK; BAD_REQUEST (``out_bytes`` not ``n`` cells, ``in`` or ``out``
 * NULL with ``n`` > 0, a value the precision cannot hold).
 */
eg_status eg_emulated_pack(eg_ctx* ctx, const double* in, uint64_t n, void* out, uint64_t out_bytes);

/**
 * Emulated cells to host float64: ``out[i]`` is the value of cell ``i`` of
 * ``in``, for ``n`` cells, on the host, before return. ``in`` holds
 * ``in_bytes`` bytes, which must be ``n`` times ``cell_bytes``; it needs no
 * alignment. Every cell decodes, exactly. ``n == 0`` with ``in_bytes == 0`` is
 * OK and touches nothing.
 * Status: OK; BAD_REQUEST (``in_bytes`` not ``n`` cells, ``in`` or ``out``
 * NULL with ``n`` > 0).
 */
eg_status eg_emulated_unpack(eg_ctx* ctx, const void* in, uint64_t in_bytes, double* out, uint64_t n);

/**
 * One float64 to one emulated cell, as ``eg_emulated_pack`` with ``n == 1``:
 * ``out_bytes`` must be ``cell_bytes``; ``out`` is untouched on a refusal.
 * Status: OK; BAD_REQUEST (``out_bytes`` not one cell, ``out`` NULL, ``x`` a
 * value the precision cannot hold).
 */
eg_status eg_emulated_pack_scalar(eg_ctx* ctx, double x, void* out, uint64_t out_bytes);

/**
 * Launch the bound plan once over each of its partitions. ``*tiles`` gets the
 * host tiles run (0 for DEVICE). A DEVICE plan of a unit with a gemm record
 * (eg_unit_meta.h) queues its cuBLAS products instead of a kernel.
 * Counters count per launch: eagle zeroes its own finished counter and its own
 * mix counters at the start of each eg_launch (and of each replay of a recorded
 * one), so ``eg_plan_counters`` reads what this launch counted; samples
 * finished before it (a mask set at bind) are not counted. A mix plane the
 * caller binds is never zeroed: the unit adds into it. Inside ``eg_run`` the
 * finished counter keeps counting over the runner's batch (``eg_runner_reset``
 * clears it). A launch allocates nothing and takes no lock but the context's.
 * Status: OK; BAD_REQUEST (a slot unbound, named by its number and name);
 * FAULT.
 */
eg_status eg_launch(eg_ctx* ctx, eg_plan* plan, uint64_t* tiles);

/**
 * ``eg_launch`` of a DEVICE plan with ``block`` threads per block in place of the unit's own for this launch only (recorded in a device
 * recording with that block). The grid covers the same samples. Status: OK; BAD_REQUEST (``block`` 0 or above the most threads the unit's
 * kernel launches with, a NULL or freed plan); NOT_WRITTEN by name (a host plan, a split unit, a unit with groups, a routed product).
 */
eg_status eg_launch_block(eg_ctx* ctx, eg_plan* plan, uint32_t block, uint64_t* tiles);

/**
 * What a plan's launch will cover, read before it runs. ``eg_plan_partitions``: the plan's partitions as made (one covering ``[0, n)``
 * when it was made with none), two-call array protocol as ``eg_graph_member_nodes``. ``eg_plan_tiles``: the tiles one launch of a HOST plan
 * runs over those partitions (a HOST_SERIAL plan runs each non-empty partition whole, as one tile, with ``*tile_size`` 0), equal to what
 * ``eg_launch`` reports for it; NOT_WRITTEN by name for a unit run in stages, segments, groups or over a live count, whose tiles
 * are known only when it runs, and for a device plan. ``eg_plan_device_capacity``: the samples the unit keeps resident on the card at its
 * registers and the wave a run launches at once (the smaller of that and the card's width); NOT_WRITTEN for a host plan.
 */
eg_status eg_plan_partitions(eg_ctx* ctx, const eg_plan* plan, int32_t cap, int64_t* base, int64_t* count, int32_t* n);
/** The tiles one launch of a host plan runs, written to ``*tiles`` and ``*tile_size`` (see the group text above). */
eg_status eg_plan_tiles(eg_ctx* ctx, const eg_plan* plan, uint64_t* tiles, uint64_t* tile_size);
/** The samples a device plan keeps resident, ``*resident``, and the wave a run launches at once, ``*wave`` (see the group text above). */
eg_status eg_plan_device_capacity(eg_ctx* ctx, const eg_plan* plan, int64_t* resident, int64_t* wave);

/**
 * Read the device entries of a plan's unit as the driver reported them at
 * load. A host plan, or a unit without a device function (a split unit), has
 * no device entry: EG_ENTRY_DEVICE is clear and every figure is 0. A routed
 * gemm unit sets EG_ENTRY_GEMM instead. Status: OK; BAD_REQUEST (``out`` NULL
 * or of another
 * ``struct_size``, a handle of another context).
 */
eg_status eg_plan_entry_figures(eg_ctx* ctx, const eg_plan* plan, struct eg_entry_figures* out);

/**
 * Read a plan's counters now (per launch: see ``eg_launch``): the finished counter (``out->finished``, the samples the
 * last launch finished, -1 when the unit finishes nothing), the steps
 * word of a unit with steps AUTO (``out->steps``, -1 when it has none), and the mix counters of every AUTO dispatch
 * group, concatenated in the unit's dispatch order, k per group, into ``mix``. Two-call protocol as ``eg_error``:
 * ``*n_mix`` always gets the count; with ``mix_cap`` 0 nothing is written; with ``0 < mix_cap < *n_mix`` the call is
 * refused. Each value is read from the plane bound at its slot, eagle's or the caller's. On a DEVICE plan the read is
 * synchronous on the context's stream, after the work queued there. ``struct_size`` as ``eg_plan_entry_figures``.
 * Status: OK; BAD_REQUEST (``out`` or ``n_mix`` NULL, ``mix`` NULL with ``mix_cap`` > 0, ``mix_cap`` negative or too
 * small, a handle of another context).
 */
eg_status eg_plan_counters(eg_ctx* ctx, const eg_plan* plan, struct eg_plan_counters* out, uint32_t* mix, int32_t mix_cap,
                           int32_t* n_mix);

/* ---- runs ---------------------------------------------------------------- */

/**
 * A run-until-done loop over bound plans. All loop policy (cadence,
 * compaction, reorder, entry choice, fused steps, persist sizing, record
 * windows, event refine) is decided here, from the unit meta and the
 * context, never by the caller.
 * A unit whose finish steps are AUTO runs one step per launch in a step of several plans (the runner writes 1 into
 * its steps word; a caller-bound steps word is refused); a fixed K above 1 there is refused.
 * Status: OK; BAD_REQUEST (a plan without a finish, every/reorder on a plan
 * without an active set, record without its derived units); NOT_WRITTEN.
 */
eg_status eg_runner_new(eg_ctx* ctx, const struct eg_runner_desc* desc, eg_runner** out);

/** Free a runner and its record. NULL-safe. */
eg_status eg_runner_free(eg_ctx* ctx, eg_runner* runner);

/**
 * Put the runner back as eg_runner_new left it, so the next eg_run starts the
 * batch over: the planes a reordering run left permuted return to sample
 * order, then the done mask (the first plan's finish mask plane, the caller's,
 * zeroed in place) and the finished and step counters are cleared, an active
 * set returns to the identity (every sample live, a reordering set's
 * permutation the identity and its counters zero), and an automatic group's
 * mix counters and a segmented group's sort state are cleared. The last
 * recorded run and the last refine results are dropped: eg_reverse then
 * refuses "no recorded run to reverse" and eg_run_events "no refine run". The
 * caller rebinds or rewrites the state planes it wants run again. On a DEVICE
 * runner the writes are queued on the context's stream with no host wait; on a
 * host runner they are done before return.
 * Status: OK; BAD_REQUEST (a plan of the runner with a slot unbound, a call
 * while recording).
 */
eg_status eg_runner_reset(eg_ctx* ctx, eg_runner* runner);

/**
 * Run until every sample is done or ``max_steps``; fill ``report``.
 * Status: OK; BAD_REQUEST (refine found no crossing with EG_NO_EVENT_REFUSE);
 * FAULT.
 */
eg_status eg_run(eg_ctx* ctx, eg_runner* runner, struct eg_run_report* report);
/* After a run every plane is in sample order, whatever compaction or reordering ran. */

/**
 * One run of ``runner`` recorded as a graph that ``eg_graph_launch`` replays (a run is a step of the recording, as in ``eg_record_begin ..
 * eg_run .. eg_record_end``, which this call is). Refusals are those of that sequence; a failure leaves no recording open.
 */
eg_status eg_runner_graph(eg_ctx* ctx, eg_runner* runner, eg_graph** graph);

/**
 * The mode and the resolved launch of the runner's last ``eg_run``. A host
 * runner has mode EG_MODE_HOST and no launch: ``block``, ``chunk`` and ``grid``
 * are -1. A device runner reports the launch of its first plan's unit
 * (``block`` and ``grid``; for PERSIST the persistent entry's, with its
 * ``chunk``): -1 before the launch is resolved (a BAND or FUSED_ONE runner at
 * its first ``eg_run``, a PERSIST runner at ``eg_runner_new``) and for a unit
 * with no device function of its own (a split unit launches per stage).
 * ``chunk`` is -1 outside PERSIST. No fill, rate or step count is reported: the
 * door does not hold them.
 * Status: OK; BAD_REQUEST (``out`` NULL or of another ``struct_size``, a
 * handle of another context).
 */
eg_status eg_runner_figures(eg_ctx* ctx, const eg_runner* runner, struct eg_runner_figures* out);

/**
 * Write the last EG_EVENTS_REFINE run's per-sample results, both from that
 * same run: ``t_stop`` (n samples, the element type of the primal's time
 * plane) and ``status`` (n samples, int8, EG_EVENT_*). Either may be NULL.
 * Status: OK; BAD_REQUEST with the reason "no refine run" (the runner has
 * not run with EG_EVENTS_REFINE) or "plane shape or dtype" (a wrong plane).
 */
eg_status eg_run_events(eg_ctx* ctx, eg_runner* runner, eg_plane* t_stop, eg_plane* status);

/**
 * Reverse the last recorded run: ``seeds`` binds cotangents by slot,
 * ``grads`` binds the caller's gradient planes by slot (overwritten).
 * Both use the PRIMAL unit's slot indices: a seed on a state output, a grad on
 * a state input or a parameter. Eagle maps them to the derived units through
 * their links (eg_unit_derived). A (PRIMAL_SLOT, GRAD) link with ``reduced`` 1
 * is summed over samples in SAMPLE order (gathered back after a reordering run)
 * with the canonical ordered tree of leaf 4096, always as a compensated pair
 * (sum, compensation); the sum lands in the caller's plane of one value. When
 * ``memory_budget`` splits the reverse into passes, each pass sums its steps
 * that way and the passes' pairs combine in pass order: bitwise the unsplit
 * sum only with one pass. Eagle owns the run-time bindings no caller sees: the
 * forward binds the tape as a one-row dummy with ``tape_on_slot`` 0 and the
 * recompute binds the real tape with 1; state adjoints alternate between two
 * buffers eagle makes, by step parity; the twin's lookup planes (finished
 * count, map) are zeroed or identity-filled; a refine run tapes one row per
 * sample. Status: OK; BAD_REQUEST (runner not recorded, unknown slot, a slot
 * with no link, a dtype mismatch); NOT_WRITTEN (a role with no old-path oracle
 * yet); FAULT.
 */
eg_status eg_reverse(eg_ctx* ctx, eg_runner* runner, const struct eg_bind_desc* seeds,
                     const struct eg_bind_desc* grads);

/* ---- graph operations ---------------------------------------------------- */

/**
 * Reduce ``in`` over samples into ``out``. Recordable.
 * Status: OK; BAD_REQUEST (shape/dtype, ``index`` with an op other than min and max); NOT_WRITTEN (an op/dtype pair: a uint32 or
 * uint64 plane takes min and max only; on a device context ``index``, EG_REDUCE_ANY and uint32 and uint64).
 */
eg_status eg_reduce(eg_ctx* ctx, const struct eg_reduce_desc* desc);

/**
 * Prefix scan of ``in`` into ``out`` along the one run-time axis. Recordable
 * (node kind EG_GNODE_SCAN, reading ``in`` and writing ``out``). Inclusive:
 * ``out[i]`` folds ``in[0..i]`` with ``op``. Exclusive (EG_SCAN_EXCLUSIVE):
 * ``out[i]`` folds
 * ``in[0..i-1]`` and ``out[0]`` is the identity of ``op``: 0 for a sum, the
 * largest value of the type for a minimum and the smallest for a maximum
 * (+infinity and -infinity for a real type). The types are int32, int64,
 * uint32, uint64, float32 and float64; an integer sum is modular, a minimum and
 * a maximum are exact (a NaN is ignored while a number has been seen, as
 * ``fmin`` and ``fmax`` do). A real sum is repeatable, the same bits on every
 * run and at any thread count, because its blocks and the order of their totals
 * depend on the extent alone; it is not the bits of a left-to-right loop, and
 * ``|out[i] - exact| <= i * u * sum(|in[0..i]|)`` with ``u`` the unit roundoff
 * of the type. ``in`` and ``out`` are 1-D, of one extent and one type, and must
 * not overlap; ``index`` (see ``eg_scan_desc``) is a recorded plane of the node
 * like ``out``. An extent of 0 writes nothing; above 2^31 - 1 elements it is
 * refused. Status: OK; BAD_REQUEST (``index`` with a sum or not an int32 plane
 * of the extent, or overlapping another plane; a NULL or foreign plane, unknown
 * flag bits or op, a plane with more than one run-time axis (the text names a
 * group over that axis as the way), ``out`` overlapping ``in`` or of another
 * type or extent, an extent above 2^31 - 1, a plane that is not contiguous, a
 * read-only ``out``); NOT_WRITTEN (a value of rank above zero, a type outside
 * the six, a device context, and on a device context ``index``).
 */
eg_status eg_scan(eg_ctx* ctx, const struct eg_scan_desc* desc);

/**
 * Stream compaction of the samples ``keep`` marks. Recordable (node kind EG_GNODE_COMPACT, reading ``keep`` and writing ``kept`` and
 * ``count``). ``keep`` is a bool plane (one byte per sample): a non-zero byte keeps the sample. ``count`` receives the number of kept
 * samples and ``kept[j]`` the index of the j-th kept sample, in sample order, for j below ``count``: the same result on every run and at
 * any thread count. The entries of ``kept`` from ``count`` on are NOT written: they hold what they held. ``kept`` is int32 or
 * uint32 of the extent of ``keep``; ``count`` is a one-element uint32 plane, which is a valid cell of a conditional
 * (``eg_cond_desc.cell``) and a valid loop limit (``eg_cond_desc.limit``) of a recording that holds the node. The three planes
 * are distinct and 1-D. An extent of 0 writes a count of 0; above 2^31 - 1 elements it is refused.
 * Status: OK; BAD_REQUEST (a NULL or foreign plane, unknown flag bits, a plane with more than one run-time axis, a ``keep`` that is
 * not a bool plane, a ``kept`` that is not a 32-bit integer plane of the extent of ``keep``, a ``count`` that is not a one-element
 * uint32 plane, planes that overlap, an extent above 2^31 - 1, a plane that is not contiguous, a read-only output); NOT_WRITTEN
 * (a device context).
 */
eg_status eg_compact(eg_ctx* ctx, const struct eg_compact_desc* desc);

/**
 * Stable sort of the samples by integer key. Recordable (node kind
 * EG_GNODE_ORDER, reading ``keys`` and writing ``order`` and
 * ``starts``). Every key lies in [0, ``bound``). ``order[j]`` is the sample that
 * lands at sorted place j; samples of equal key keep their sample order, so the
 * permutation is the same on every run and at any thread count. ``starts[k]``
 * is the first sorted place of key k and ``starts[bound]`` is the sample count.
 * The host sorts 8 bits of the key per pass, only as many passes as
 * ``bound`` needs. A key outside [0, ``bound``) fails the call (eagerly) or the
 * replay (recorded) with the number of such keys;
 * ``order`` and ``starts`` are then unspecified. ``keys`` is a 1-D integer
 * plane of 8, 16, 32 or 64 bits, ``order`` an int32 or uint32 plane of its
 * extent, ``starts`` an int32 or uint32 plane of ``bound + 1`` elements; the
 * three are distinct. An extent of 0 writes ``starts`` all zero; above 2^31 - 1
 * elements, or a ``bound`` above 2^31 - 1, it is refused. Status: OK;
 * BAD_REQUEST (a NULL or foreign plane, unknown flag bits, a ``bound`` below 1
 * or above 2^31 - 1, a plane with more than one run-time axis, a ``keys`` that
 * is not an integer plane, an ``order`` or ``starts`` that is not a 32-bit
 * integer plane of the stated extent, planes that overlap, an extent above 2^31
 * - 1, a plane that is not contiguous, a read-only output, a key outside [0,
 * ``bound``)); NOT_WRITTEN (a real ``keys`` plane, a device context).
 */
eg_status eg_order_by_key(eg_ctx* ctx, const struct eg_order_desc* desc);

/**
 * Permute planes in place by an order. Recordable (node kind EG_GNODE_REORDER,
 * reading ``order`` and reading and writing every plane of ``planes``).
 * Afterwards ``p[j]`` holds what ``p[order[j]]`` held, for every plane p, so an
 * ``order`` that is the output of ``eg_order_by_key`` sorts every plane by that
 * key. The result is the same bytes at any thread count. A repeated entry of
 * ``order`` is the caller's broken promise (the planes then hold a sample twice
 * and another not at all) and is not detected; an entry outside [0, n) fails
 * the call (eagerly) or the replay (recorded) with the number of such entries,
 * found in one pass before anything moves, so the planes are then untouched.
 * The planes are distinct from each other and from ``order``, contiguous and
 * writable, and all have the sample extent n of ``order`` as their last axis; a
 * plane of a vector value, (rows..., n), moves every row by the same order. The
 * runtime moves elements of 1, 2, 4, 8 or 16 bytes and a plane's element is at
 * most 8, so no plane meets that limit; its groups of 64 planes are not a limit
 * of the call. An extent above 2^31 - 1 is refused. Status: OK; BAD_REQUEST (a
 * NULL or foreign plane, unknown flag bits, ``n_planes`` 0, a plane with no
 * sample axis, planes whose last axis is not the extent of ``order``, an
 * ``order`` that is not an int32 or uint32 plane of one axis, planes that
 * overlap, an extent above 2^31 - 1, a plane that is not contiguous, a
 * read-only plane, an entry of ``order`` outside [0, n)). On a device context the planes are staged and
 * gathered back on the context's stream; the entries outside [0, n) are counted on the device before anything
 * moves, the eager call waits for the count, and a replay fails at the next ``eg_graph_launch`` or ``eg_sync``.
 */
eg_status eg_reorder(eg_ctx* ctx, const struct eg_reorder_desc* desc);

/**
 * Copy ``src`` into ``dst`` (same shape and dtype). Two planes on one side
 * copy on that side; one host plane and one device plane of the context's
 * device copy across, either way, on the context's stream, and the call
 * returns once the copy has finished: the host plane may be pageable or
 * pinned and is the caller's again on return. ``eg_sync`` orders it like any
 * op. Recorded on a device context, a same-side copy is kept as it is, and a
 * host<->device copy does not wait: it reads or writes the host plane when the
 * graph runs. On page-locked memory (a plane made with ``eg_plane_new``
 * EG_MEM_PINNED, or a range the driver knows as pinned) it is one memcpy node of
 * the capture and the plane stays the caller's, alive until the graph has run.
 * On pageable memory (``eg_plane_new`` of EG_MEM_HOST, or a plain array) the
 * graph copies through page-locked memory of its own, of the size of the plane,
 * with a host node that moves the bytes to or from the plane: it holds the plane
 * and that memory until ``eg_graph_free``, and a replay costs one host copy more.
 * The driver runs no host node inside a conditional arm or a WHILE body, so a
 * pageable host plane there is refused NOT_WRITTEN by name, the recording left
 * open, with the way out in the reason; a graph that holds one is, as any graph
 * with a host node, no step graph of a device runner. Either way
 * ``eg_graph_describe`` shows one EG_GNODE_COPY
 * node reading ``src`` and writing ``dst``: the direction is the side of each
 * plane (kDLCPU or kDLCUDAHost against kDLCUDA). In a graph ended with
 * EG_RECORD_DIFF its reverse is the copy back: the adjoint of a host->device
 * copy is a device->host copy of the device plane's adjoint, added to the host
 * plane's adjoint, which lives in host memory the door makes;
 * ``eg_graph_reverse`` takes seeds and gradient planes of the side of the graph
 * plane they name. A host plane that a later leaf overwrites after an earlier
 * leaf of a DIFF recording read it keeps its first contents in the tape; when
 * the later leaf sits inside a WHILE, ``eg_record_end`` refuses it NOT_WRITTEN.
 * Status: OK;
 * BAD_REQUEST (shape, dtype, access); NOT_WRITTEN (a pageable host plane in a
 * recorded arm or body); FAULT (no page-locked memory for it).
 */
eg_status eg_copy(eg_ctx* ctx, eg_plane* src, eg_plane* dst);

/* ---- transforms ---------------------------------------------------------- */

/** Which transform an ``eg_fft`` makes. */
typedef int32_t eg_fft_kind;
#define EG_FFT_C2C 0 /**< complex to complex; forward unless EG_FFT_INVERSE */
#define EG_FFT_R2C 1 /**< real to complex, forward */
#define EG_FFT_C2R 2 /**< complex to real, inverse; the input is left unchanged */

/** numpy's ``norm``, with n the product of the transformed lengths (the REAL side for R2C and C2R). */
typedef int32_t eg_fft_norm;
#define EG_FFT_NORM_BACKWARD 0 /**< forward unscaled, inverse scaled by 1/n */
#define EG_FFT_NORM_FORWARD 1  /**< forward scaled by 1/n, inverse unscaled */
#define EG_FFT_NORM_ORTHO 2    /**< both scaled by 1/sqrt(n) */

/** ``eg_fft_desc.flags``. */
#define EG_FFT_INVERSE (1u << 0) /**< C2C only: the inverse direction */
#define EG_FFT_ADJOINT (1u << 1) /**< the plan is the adjoint of the transform described: its ``in`` has that
                                      transform's output shape and its ``out`` that transform's input shape */

/**
 * INPUT to ``eg_fft_new``. Complex data is a float plane whose last axis has
 * extent 2 (real part, imaginary part); ``shape`` counts complex elements, or
 * for R2C and C2R the elements of the REAL side, and never the trailing 2. A
 * real transform halves the last of ``axes``: its complex side has
 * ``shape[axis] / 2 + 1`` bins there (n even: bins 0 and n/2 are real).
 */
struct eg_fft_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;          /**< EG_FFT_* */
    eg_fft_kind kind;  /**< EG_FFT_C2C, EG_FFT_R2C or EG_FFT_C2R */
    eg_fft_norm norm;  /**< the scaling, EG_FFT_NORM_* */
    uint32_t dtype_bits;     /**< 32 or 64: the float width of both planes */
    int32_t ndim;            /**< data axes, >= 1 */
    const int64_t* shape;    /**< ndim extents; a transformed axis needs one >= 1 */
    int32_t n_axes;          /**< >= 1 */
    int32_t reserved0;  /**< reserved: 0 on input, written 0 on output */
    const int32_t* axes;     /**< n_axes distinct axes in [0, ndim) */
};

/**
 * Make a transform plan for the context's target: a host context runs
 * pocketfft, a device context cuFFT on the context's stream. cuFFT is opened
 * at the first device plan (libcufft.so.12, then .11) and is not linked, so
 * the door loads without it. With EG_FFT_ADJOINT the plan is the adjoint
 * T^H of the transform T the descriptor names, as the real inner product
 * over the float data: C2C runs the other direction with norm BACKWARD and
 * FORWARD swapped (ORTHO stays); R2C^H is C2R and C2R^H is R2C, norm swapped,
 * and the door applies the Hermitian weight, which for the bins k of the
 * halved axis with 0 < k < last (last = m - 1 for even n, m for odd n, with
 * m = n / 2 + 1) halves the input of R2C^H before it runs and doubles the
 * output of C2R^H after. So the jvp of a transform is a run of its own plan
 * and its vjp a run of its adjoint plan; no elementwise multiply is the
 * caller's. Allocates (device: cuFFT work area and the C2R input copy), so it
 * is not recordable: refused between eg_record_begin and eg_record_end.
 * Status: OK; BAD_REQUEST (unknown flag, kind or norm; ``dtype_bits`` not a
 * float width; ``ndim`` < 1, ``shape`` NULL, a negative extent or a
 * transformed axis of length 0; no axes, a repeated or out-of-range axis;
 * INVERSE on R2C or C2R; a call while recording); NOT_WRITTEN (float width 16
 * or 128, a size past the 32-bit counts cuFFT takes); FAULT (cuFFT not
 * loadable, naming the files tried; a cuFFT or CUDA error).
 */
eg_status eg_fft_new(eg_ctx* ctx, const struct eg_fft_desc* desc, eg_fft** out);

/**
 * Run the plan once, ``in`` -> ``out``. Device: queued on the context's
 * stream with no allocation and no wait, so legal inside a recording (the
 * graph keeps the plan alive); host: run before return, or kept and replayed
 * while recording. ``in`` == ``out`` is allowed for C2C only. The planes are
 * on the plan's target (host or device), compact, ``out`` writable, float of
 * the plan's width, with the shapes the descriptor implies: C2C (shape, 2)
 * both; R2C (shape) in, (shape with the halved axis n/2+1, 2) out; C2R the
 * reverse; an ADJOINT plan the shapes of the transform it runs.
 * Status: OK; BAD_REQUEST (a plane of the wrong width, shape, target or
 * access, R2C or C2R with ``in`` overlapping ``out``, a C2C overlap that is
 * not exact); FAULT (a cuFFT or CUDA error).
 */
eg_status eg_fft_run(eg_ctx* ctx, eg_fft* plan, eg_plane* in, eg_plane* out);

/** Drop the caller's reference to a plan; a recording that runs it keeps it.
 * NULL-safe. */
eg_status eg_fft_free(eg_ctx* ctx, eg_fft* plan);

/* ---- matrix products ----------------------------------------------------- */

/**
 * INPUT to ``eg_gemm_new``: the product ``C = op(A) op(B)`` (``C += `` with EG_GEMM_ACCUMULATE) of three row-major
 * matrices, stated as STORED shapes: op(A) is (m, k) and A is stored (k, m) under EG_GEMM_TRANS_A, op(B) is (k, n) and
 * B is stored (n, k) under EG_GEMM_TRANS_B, C is stored (m, n), or (n, m) under EG_GEMM_TRANS_C.
 */
struct eg_gemm_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;                /**< EG_GEMM_* */
    uint32_t dtype_bits;           /**< 32 or 64: the float width of the three planes */
    int32_t reserved0;  /**< reserved: 0 on input, written 0 on output */
    int64_t a_rows;     /**< rows of A as stored, in 1 .. 2^31 - 1 */
    int64_t a_cols;     /**< columns of A as stored, in 1 .. 2^31 - 1 */
    int64_t b_rows;     /**< rows of B as stored, in 1 .. 2^31 - 1 */
    int64_t b_cols;     /**< columns of B as stored, in 1 .. 2^31 - 1 */
    int64_t c_rows;     /**< rows of C as stored, in 1 .. 2^31 - 1 */
    int64_t c_cols;     /**< columns of C as stored, in 1 .. 2^31 - 1 */
};

/**
 * Make a matrix product for the context's target: a host context runs a plain
 * ordered triple loop (reference speed, deterministic, the same bits at any
 * thread count), a device context cuBLAS (opened at the first device product or
 * gemm plan, libcublas.so.13 then .12, never linked) on the context's stream,
 * with the handle made here as
 * ``eg_plan_new`` makes a gemm plan's. A reduce against ones is a product with
 * ``b_cols`` 1 whose ones plane the caller owns. Allocates (the handle), so it
 * is not recordable: refused between eg_record_begin and eg_record_end.
 * Status: OK;
 * BAD_REQUEST (``out`` or ``desc`` NULL, another ``struct_size``, unknown flag
 * bits, ``dtype_bits`` not 32 or 64, an extent below 1 or above 2^31 - 1,
 * contracted extents that disagree, a C stored other than the product's, a call
 * while recording); FAULT (cuBLAS not loadable, naming the files tried; a
 * cuBLAS or CUDA error).
 */
eg_status eg_gemm_new(eg_ctx* ctx, const struct eg_gemm_desc* desc, eg_gemm** out);

/**
 * Run the product once over the planes ``a``, ``b``, ``c`` (the plan's stored shapes). Device: queued on the context's
 * stream with no allocation and no wait, so legal inside a recording; host: run before return, or kept and replayed
 * while recording. Each plane is 2-D, on the product's target, float of its width, writable for ``c``, with ``rows``
 * rows as stated and a row stride (its second extent) of at least the stated columns, so a wider plane serves a column
 * slice. ``c`` must not overlap ``a`` or ``b``. A recording keeps the handle's shape, not the handle: ``eg_gemm_free``
 * before the graph runs is safe; the planes stay the caller's, alive until the graph has run.
 * Status: OK; BAD_REQUEST (a NULL or foreign handle, a plane of the wrong rank, rows, row stride, width, target or
 * access, ``c`` overlapping an input); FAULT (a cuBLAS or CUDA error).
 */
eg_status eg_gemm_run(eg_ctx* ctx, eg_gemm* gemm, eg_plane* a, eg_plane* b, eg_plane* c);

/** Drop the caller's reference to a product; a host recording that runs it keeps it. NULL-safe. */
eg_status eg_gemm_free(eg_ctx* ctx, eg_gemm* gemm);

/* ---- host nodes ---------------------------------------------------------- */

/**
 * The caller's function of a host node. ``planes`` holds ``n`` borrowed views, in the order the planes were declared at
 * ``eg_host_call``: each entry is a BORROWED ``DLManagedTensorVersioned`` (dlpack.h) with kDLCPU, or kDLCUDA for a device plane,
 * its version filled, a NULL deleter, and DLPACK_FLAG_BITMASK_READ_ONLY set on a plane declared EG_ACCESS_READ only (not on one declared
 * WRITE or READ|WRITE). The callee never calls the deleter and must not keep a view past the call. The function reads the planes
 * declared EG_ACCESS_READ and writes the ones declared EG_ACCESS_WRITE; a write to any other plane is the caller's fault, which the
 * door neither detects nor repairs. It must not call the door on this context: the context is busy, and such a call is refused
 * BAD_REQUEST naming the host node. It runs on the thread that called ``eg_host_call``, ``eg_graph_launch``, ``eg_run`` or
 * ``eg_graph_reverse``, never on a driver thread. Nonzero return = failure.
 */
typedef int32_t (*eg_host_fn)(void* user, int32_t n, struct DLManagedTensorVersioned* const* planes);

/**
 * The reverse of a host node's function, called by ``eg_graph_reverse`` for a graph ended with EG_RECORD_DIFF. All four arrays
 * hold ``n`` entries, one per declared plane, each a borrowed view as in ``eg_host_fn`` (READ_ONLY on ``primals`` and ``adjoints_in``, not on
 * ``adjoints_out``), and a view is valid only during the call. ``primals[i]`` is the plane declared with
 * EG_ACCESS_READ as the node read it (the door keeps a copy when a later node overwrites it), else NULL. ``adjoints_in[i]`` is
 * the adjoint of a float plane declared with EG_ACCESS_WRITE, else NULL. ``adjoints_out[i]`` is a fresh zeroed view for a float
 * plane declared with EG_ACCESS_READ, else NULL: the function writes into it the adjoint it pulls back to that plane, and the door
 * adds it to the running adjoint of the plane (a plane declared READ|WRITE has its running adjoint replaced by it, as the forward
 * overwrote the plane). A plane that is not float has no adjoint: its ``adjoints_in`` and ``adjoints_out`` entries are NULL. The
 * restrictions of ``eg_host_fn`` apply. Nonzero return = failure.
 */
typedef int32_t (*eg_host_vjp_fn)(void* user, int32_t n, struct DLManagedTensorVersioned* const* primals,
                                  struct DLManagedTensorVersioned* const* adjoints_in, struct DLManagedTensorVersioned* const* adjoints_out);

/** Called once with ``user`` when the last reference to the host node drops (see ``eg_host_node_free``), on the thread that drops
 *  it, or at ``eg_ctx_free`` for a node still alive then; after that call has released the context's lock. */
typedef void (*eg_host_release_fn)(void* user);

/** How ``eg_host_call`` declares a plane: the access is the hazard the door orders the node by. READ|WRITE is read, then written in place. */
#define EG_ACCESS_READ 1u
#define EG_ACCESS_WRITE 2u

/** ``eg_host_node_desc.flags``: the reverse of this node (its ``vjp``) is not bit-reproducible, so every gradient that flows through it
 *  is reported not bitwise by ``eg_graph_reverse`` (``bitwise[k]`` is 0; under EG_REVERSE_STRICT the call is refused naming the node). */
#define EG_HOST_NODE_NOT_BITWISE (1u << 0)

/** INPUT to ``eg_host_node_new``. */
struct eg_host_node_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;               /**< EG_HOST_NODE_NOT_BITWISE, or 0 */
    const char* name;             /**< shown by ``eg_graph_describe`` and in refusals and failures; copied; required, not empty */
    eg_host_fn fn;                /**< required */
    eg_host_vjp_fn vjp;           /**< NULL: none. A graph ended with EG_RECORD_DIFF and reversed with a gradient flowing through the node is refused by name */
    void* user;                   /**< handed back to every callback */
    eg_host_release_fn release;   /**< NULL: none */
};

/**
 * Make a host node: one opaque callback the door runs where a launch would run, for work the door cannot express as a unit (a
 * caller's own function, a custom reverse step, a node kind of the caller's). The door never asks the function about targets, shapes
 * or scheduling: what it reads and writes is what ``eg_host_call`` declares, and ordering, hazard edges, forks, waits, the
 * description and the reverse's copies all follow from those declarations.
 * A host node is reference-counted like a plan. ``eg_host_node_free`` drops the caller's reference; a recorded graph holds its own,
 * so a free while a graph holds the node is deferred, and ``release(user)`` runs exactly once, when the last reference drops.
 * Status: OK; BAD_REQUEST (``desc`` or ``out`` NULL, ``name`` NULL or empty, ``fn`` NULL, an unknown flag).
 */
eg_status eg_host_node_new(eg_ctx* ctx, const struct eg_host_node_desc* desc, eg_host_node** out);

/** Drop the caller's reference to a host node; a recorded graph that runs it keeps it. NULL-safe. */
eg_status eg_host_node_free(eg_ctx* ctx, eg_host_node* node);

/**
 * Run the host node now, or record it while recording, exactly as ``eg_launch`` does for a plan. ``planes`` and ``access`` hold
 * ``n_planes`` entries; each plane is declared EG_ACCESS_READ, EG_ACCESS_WRITE or both, and no plane is declared twice.
 * Not recording: on a device context the door first synchronizes the context's stream, so every device plane is ready; the callback
 * then runs on this thread, and may read and write device planes in place, also with its own library enqueued on
 * ``eg_ctx_info.stream``; the door's next work on that stream is ordered after what the callback enqueued there. Recording on a
 * host context: the node is kept wherever a launch may be recorded (an arm, a fork branch, a WHILE body), holds a reference to the
 * node and the planes, and is replayed in recording order by ``eg_graph_launch``; ``eg_graph_describe`` reports it as
 * EG_GNODE_HOST with its name and the declared planes. Recording on a device context: the host node is a segment boundary of the
 * graph, like ``eg_run`` of a DEVICE runner: the capture ends before it, ``eg_graph_launch`` synchronizes the stream, calls the
 * function on its own thread and starts the next capture after it. Inside a conditional arm, a fork branch or a WHILE of a device
 * recording it is refused NOT_WRITTEN by name, the recording left open.
 * Reverse: with ``vjp`` set, a host node in an EG_RECORD_DIFF graph is a leaf of the reverse (see ``eg_host_vjp_fn``). A host node
 * with no vjp is refused by ``eg_graph_reverse``, BAD_REQUEST naming the node, when a gradient flows through it, and skipped when
 * no gradient reaches the planes it writes. A host node inside a WHILE body of an EG_RECORD_DIFF recording that writes planes the
 * tape tracks is refused NOT_WRITTEN at ``eg_record_end``. On a device context an EG_RECORD_DIFF graph keeps the node as a segment
 * of the reverse's stream too: the door synchronizes it before the vjp.
 * Failure: a nonzero return of the function stops the call: the door function that ran it (``eg_host_call``, ``eg_graph_launch``,
 * ``eg_graph_reverse``) returns FAULT "host node '<name>' failed (<code>)"; a replay stops there, and the planes written so far stay
 * written. The caller keeps its own exception.
 * Status: OK; BAD_REQUEST (a NULL or foreign handle, ``n_planes`` below 0 or planes or access missing, an access other than 1, 2 or 3,
 * a plane declared twice, a plane that is not contiguous (the text names the array and a contiguous copy as the way), a host-only context given a
 * device plane); NOT_WRITTEN (the device refusals above); FAULT (the function failed).
 */
eg_status eg_host_call(eg_ctx* ctx, eg_host_node* node, int32_t n_planes, eg_plane* const* planes, const uint32_t* access);

/* ---- child graphs -------------------------------------------------------- */

/** ``eg_child_graph_desc.vjp_role``: how the reverse graph uses one of its
 * buffers. */
#define EG_CHILD_VALUE                                                         \
    1u /**< a reverse buffer filled with the forward plane as the node read it \
        */
#define EG_CHILD_COTANGENT                                                     \
    2u /**< a reverse buffer filled with the adjoint of a written float plane  \
        */
#define EG_CHILD_GRADIENT                                                      \
    3u /**< a reverse buffer, zeroed, then added into the adjoint of a read    \
          float plane */
/** ``eg_child_graph_desc.flags``: the reverse graph is not bit-reproducible, so
 * every gradient that flows through the node is reported not bitwise by
 * ``eg_graph_reverse``, as for EG_HOST_NODE_NOT_BITWISE. */
#define EG_CHILD_NOT_BITWISE (1u << 0)
/** ``eg_child_graph_desc.flags``: the node is held constant in a reverse, as a
 * launch listed in ``eg_record_end_desc.constants`` is: ``eg_graph_reverse``
 * skips it and no gradient passes through it. Not together with a ``vjp``. */
#define EG_CHILD_CONSTANT (1u << 1)

/** INPUT to ``eg_record_child_graph``: 80 bytes, no implicit padding (LP64, as
 * the layout pin asserts). */
struct eg_child_graph_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags; /**< EG_CHILD_NOT_BITWISE, EG_CHILD_CONSTANT, or 0 */
    uint64_t graph; /**< a CUgraph another library captured; the door clones it
                       at the call */
    uint64_t vjp;   /**< 0, or the CUgraph of its reverse; cloned at the call */
    const char* name; /**< shown by ``eg_graph_describe`` and in refusals;
                         copied; required, not empty */
    eg_plane* const* planes; /**< ``n_planes``: the memory the graph reads or
                                writes, as declared */
    const uint32_t*
        access; /**< per plane: EG_ACCESS_READ, EG_ACCESS_WRITE, or both */
    eg_plane* const* vjp_planes; /**< ``n_vjp_planes``: the buffers the reverse
                                    graph was captured over */
    const int32_t* vjp_of;    /**< per vjp plane: the index in ``planes`` of the
                                 forward plane it serves */
    const uint32_t* vjp_role; /**< per vjp plane: EG_CHILD_VALUE,
                                 EG_CHILD_COTANGENT or EG_CHILD_GRADIENT */
    int32_t n_planes;         /**< at least 1 */
    int32_t n_vjp_planes;     /**< 0 when ``vjp`` is 0 */
};

/**
 * Record a driver graph that another library captured as ONE node of the open
 * recording of a device context: recording only, never run now. The door clones
 * ``graph`` (and ``vjp``) at the call and keeps the clones on the recording; it
 * adds the clone as one child node at the capture tip of the stream being
 * recorded (the main capture or a fork branch's): after the nodes before it in
 * its branch, before those after it, in every replay, with no host step. A
 * recording ended with EG_RECORD_DIFF captures twice, and the second capture
 * adds the same clone again; the clones are freed at ``eg_record_end`` (after
 * instantiation) or
 * ``eg_record_abort``. The node holds each plane and vjp plane until
 * ``eg_graph_free``. ``planes`` and ``access`` DECLARE what the captured
 * kernels read and write: ordering, the race check of ``eg_record_fork_end``
 * and the description follow from them, and a declaration that lies is the
 * caller's fault, which the door cannot see. Per context the door keeps, for
 * each graph handle recorded by a live graph or the open recording, the memory
 * of its declared planes (for a ``vjp`` handle, of its buffers): the same handle
 * recorded again over other memory is refused, because a captured graph keeps
 * the arrays it was captured with; this table is state of the context. The
 * driver may give a graph made later the handle of one the caller destroyed:
 * such a handle can only be refused here, never taken over other memory than
 * the entry's. A caller that meets this frees the ``eg_graph`` that holds the
 * entry first, or keeps its captured graph alive for as long as that
 * ``eg_graph`` lives.
 * ``eg_graph_describe`` shows the node as EG_GNODE_CHILD, its ``unit`` the
 * name; a child graph cannot be switched off with
 * ``eg_graph_node_enable``.
 * Reverse: with ``vjp`` set, the node is a leaf of the reverse of an
 * EG_RECORD_DIFF graph. At each ``eg_graph_reverse`` the door fills every
 * EG_CHILD_VALUE buffer with the forward plane as the node read it, every
 * EG_CHILD_COTANGENT buffer with the adjoint of the written float plane it
 * serves, zeroes every EG_CHILD_GRADIENT buffer, launches the reverse graph
 * once on the context's stream, and adds each GRADIENT buffer into the adjoint
 * of the float plane it serves (a plane declared READ|WRITE has its adjoint
 * replaced). With no ``vjp``, a gradient that flows through the node is refused
 * by name by ``eg_graph_reverse``, unless EG_CHILD_CONSTANT holds it constant.
 * The reverse buffers belong to the reverse graph alone: a node recorded later
 * that names memory of one is refused BAD_REQUEST by name, the recording as it
 * was. A VALUE buffer may be its own plane when the graph only reads it and no
 * later node writes it: ``eg_record_end`` with EG_RECORD_DIFF refuses such a
 * write NOT_WRITTEN by name, the recording left open. The checks run before the driver is asked,
 * and a refusal changes nothing (the recording is as before the call, and the
 * driver's last error is cleared):
 * BAD_REQUEST: not recording; ``desc`` NULL or of another size; ``name`` NULL
 * or empty; an unknown flag; EG_CHILD_CONSTANT with a ``vjp``; ``graph`` 0; ``n_planes`` below 1 or
 * ``planes`` or ``access`` NULL; an access other than 1, 2 or 3; a plane NULL,
 * freed, of another context, declared twice or not contiguous; ``vjp`` 0 with
 * ``n_vjp_planes`` above 0; a negative ``n_vjp_planes``, or ``vjp_planes``,
 * ``vjp_of`` or ``vjp_role`` NULL with ``n_vjp_planes`` above 0; per vjp plane:
 * ``vjp_of`` outside ``planes``, a role other than 1, 2 or 3, VALUE of a plane
 * the node does not read, COTANGENT of a plane it does not write or that is not
 * float, GRADIENT of a plane it does not read or that is not float, the same
 * (plane, role) twice, a dtype or shape different from the forward plane's, a
 * buffer over the memory of one of ``planes``, of another reverse buffer or of a
 * plane of another node recorded so far (except a VALUE buffer that is its own
 * plane, declared read only); on a device context also a plane
 * that is not memory of its device, a graph or a ``vjp`` recorded before over
 * other memory,
 * and a handle the driver cannot add as a child graph (an executable graph).
 * NOT_WRITTEN: a host context (a driver graph is device work); a graph that
 * holds a memory allocation, a memory free or a conditional node, which the
 * driver does not take inside a child graph; a node a conditional arm or loop
 * body cannot hold; a node the driver does not take inside a child graph.
 * FAULT: any other driver error.
 */
eg_status eg_record_child_graph(
    eg_ctx* ctx, const struct eg_child_graph_desc* desc);

/**
 * Start recording: until ``eg_record_end``, ``eg_launch``, ``eg_run``,
 * ``eg_reduce``, ``eg_copy``, ``eg_fft_run``, ``eg_gemm_run``, ``eg_host_call``
 * and the conditional calls are recorded, not run. Host: an ordered list
 * replayed in C. Device: a capture on the context's stream (so device work the
 * caller issues on that stream between begin and end is captured too).
 *
 * On a device context, ``eg_launch`` of a host plan, ``eg_run`` of a host
 * runner, ``eg_reduce`` and ``eg_copy`` of host planes are recorded as HOST
 * nodes of the capture: the driver's host-function launch calls one function
 * inside this library, on the context's host team, in stream order at each
 * replay. No caller code runs, and the step makes no CUDA call. The graph holds
 * a reference to every plan, runner and plane a host node runs until
 * ``eg_graph_free`` (which waits for the context's stream to be idle first) or
 * ``eg_ctx_free``. A host node cannot return an error to a caller: the first
 * failure is kept on the graph, and the next ``eg_graph_launch`` of it or
 * ``eg_sync`` of the context returns FAULT naming the step, and clears it.
 * ``eg_reverse`` is not recorded on a device context (NOT_WRITTEN). A recorded
 * ``eg_run`` replays as a restart: at every ``eg_graph_launch``, plain or
 * EG_RECORD_DIFF, ``eg_runner_reset`` and then the run, so each launch runs the
 * batch from its start and, for an EG_RUN_RECORD runner, keeps its own record.
 * A DEVICE plan of a split unit, or of a unit with companions or cells, is
 * captured with its stages and folds; each replay adds into the companion the
 * plan holds, and an ordered scatter's dropped adds fail the replay as a host
 * node's failure does. NOT_WRITTEN by name: cells over a set with a map or over
 * no samples; an ordered scatter inside a conditional. At ``eg_graph_launch`` a
 * rebound split plan or a rebound cell is BAD_REQUEST: record again. The
 * ``eg_run`` of a DEVICE runner on a device context is not a host node: the
 * capture ends there, and ``eg_graph_launch`` replays the graph as its captures
 * and those runs in the order recorded, each run eagerly on the context's
 * stream (it reads back and synchronizes, which a captured graph cannot). A
 * graph with no such run is one capture. The description and the rebinding of a
 * plan's arguments cover every capture. A run inside a conditional arm, a fork
 * branch or a WHILE is refused NOT_WRITTEN, the recording left open: record it
 * outside them. One rule for every refusal between ``eg_record_begin`` and
 * ``eg_record_end``: a refused recording call changes nothing, the recording is
 * as it was before the call (a race refused at ``eg_record_fork_end`` leaves
 * the fork open). The caller may go on, or end the recording with
 * ``eg_record_abort``. One failure is no refusal: a device ``eg_record_end``
 * that returns FAULT (the capture failed, or the device gave no memory or graph
 * for it) has ended the recording, and no graph results. Status: OK;
 * BAD_REQUEST (already recording).
 */
eg_status eg_record_begin(eg_ctx* ctx);

/** Discard the open recording, from any state (an open fork or conditional, an empty branch, a half-recorded run): every plan, runner,
 *  transform plan and plane it holds is released, and on a device context its capture is ended and destroyed with its pending driver
 *  error cleared, so a launch, a bind or a new ``eg_record_begin`` that follows works. No graph results. Status: OK when it discarded a
 *  recording; BAD_REQUEST "eg_record_abort: no open recording" otherwise. */
eg_status eg_record_abort(eg_ctx* ctx);

/** Open a conditional on ``desc->cell``; its first arm is being recorded. A fork may open inside an arm and a
 *  conditional inside a fork branch; a fork opened inside an arm must be closed before the arm or the conditional ends.
 *  Status: OK; BAD_REQUEST (not recording; a cell that is not a one-element int32 or uint32 plane; EG_COND_NEGATE on SWITCH;
 *  ``max_iters`` below 0 or on a kind other than WHILE); NOT_WRITTEN (IF_ELSE / SWITCH without the capability bit). */
eg_status eg_record_cond_begin(eg_ctx* ctx, const struct eg_cond_desc* desc);

/** Close the current arm and start the next: IF and WHILE have one arm, so a
 *  second is BAD_REQUEST ("all are open"); IF_ELSE takes its second arm here and
 *  a third is refused; SWITCH moves to the next case and is refused past its
 *  ``n_arms``-th. With no conditional open: BAD_REQUEST. Status: OK; BAD_REQUEST. */
eg_status eg_record_cond_arm(eg_ctx* ctx);

/** Close the innermost conditional. Status: OK; BAD_REQUEST (also a fork still open inside it). */
eg_status eg_record_cond_end(eg_ctx* ctx);

/**
 * Open a fork and its branch 0. The nodes recorded until ``eg_record_fork_branch`` or ``eg_record_fork_end`` form that
 * branch. Forks nest; a fork inside a conditional arm and a conditional inside a branch are legal.
 * Status: OK; BAD_REQUEST (not recording).
 */
eg_status eg_record_fork_begin(eg_ctx* ctx);

/** Close the current branch and open the next. Status: OK; BAD_REQUEST (no fork open, or a conditional still open inside the
 *  branch; an empty branch). */
eg_status eg_record_fork_branch(eg_ctx* ctx);

/**
 * Close the last branch and join: the next node waits for every branch. Before joining, the door checks the hazards between
 * the branches: two nodes in different branches of this fork that touch overlapping memory, at least one of them writing,
 * with no ``eg_record_wait`` between them, are a race and refused BAD_REQUEST naming both node ordinals (0-based, in
 * recording order, a conditional's own test counting as a node reading its cell and baseline), both slots and the hazard (RAW, WAR or
 * WAW). The hazards come from each node's slots (a unit slot's role: read, write or both) and from the memory of the planes
 * (eagle/graph/Edges.h). A refused race leaves the fork open. Replay: the branches may run at the same time (a device graph: parallel branches; the host: in
 * recording order, one legal schedule); the values equal the run in recording order. Status: OK; BAD_REQUEST (no fork open,
 * a conditional still open inside the branch, an empty branch, a race).
 */
eg_status eg_record_fork_end(eg_ctx* ctx);

/**
 * Inside a fork branch: the nodes recorded after this call run after the nodes of the earlier sibling branches that write
 * ``planes``, which removes the hazards between those nodes. Status: OK; BAD_REQUEST (outside a fork branch; a plane no
 * earlier sibling branch writes; a plane this branch has written; a NULL or foreign plane; ``n_planes`` below 1).
 */
eg_status eg_record_wait(eg_ctx* ctx, int32_t n_planes, eg_plane* const* planes);

/** ``eg_graph_description.flags`` of the description of a recording that is
 * still open (``eg_graph_describe`` with a NULL graph). */
#define EG_DESCRIBE_RECORDING (1u << 1)

#define EG_RECORD_DIFF                                                         \
    (1u << 0) /**< plan the recording for ``eg_graph_reverse`` (launches,      \
                 copies, reduces, scans, reorders, transforms and products) */

/** One recorded launch a gradient flows through, and the vjp unit that reverses
 * it. ``launch`` is the 0-based ordinal of the ``eg_launch`` inside the
 * recording (a plan launched twice is two ordinals; the ordinal counts every
 * ``eg_launch`` in call order, whether its plan is a host or a DEVICE plan). The vjp is a unit of the
 * launch's library whose derived record (``eg_unit_derived``, ``of_unit`` the
 * launch's unit) links each of its slots to a slot of the launch:
 * (PRIMAL_SLOT, VALUE) the primal value, (PRIMAL_SLOT, ADJOINT_IN) the
 * cotangent of a written plane, (PRIMAL_SLOT, ADJOINT_OUT) what is left of that
 * cotangent before the launch, (PRIMAL_SLOT, GRAD) the gradient of a read
 * (``reduced`` 1: a one-cell shared parameter plane, summed over samples; of a
 * by-value uniform ``reduced`` is 1 and the slot holds one row per sample,
 * which ``eg_graph_reverse`` sums when the caller asks the parameter in
 * ``value_grads``), (PRIMAL_SLOT, FINISHED) the plane as the launch left it
 * (the value the launch finished, not the one it read; in a WHILE, as that pass
 * left it). The links decide; no other link (a tape row, a step plane, a time
 * start copy) is written. The vjp may be a split unit (its stages in ``deps``):
 * eagle makes the planes its stages share.
 *
 * A store ends the adjoint of its plane, unless the vjp links ADJOINT_OUT of
 * it: eagle binds that slot (a store target, not zeroed) to a copy of the
 * adjoint, the vjp stores zero at exactly the elements the launch stored and
 * nothing else, and what is left passes to the earlier writers and to the value
 * before the graph, which is then an input. A launch may leave elements
 * unstored when its unit has a TERMINATED slot or stores through a PLANE_OUT
 * slot that is not zeroed (a gemm unit stores whole) or runs over an index set
 * or an active set (it leaves the unlisted samples): without ADJOINT_OUT such
 * a store is refused by ``eg_graph_reverse`` where the value before it matters.
 *
 * A launch over an index set or a caller's active set (host) is reversed over
 * the samples its map listed at the launch: the vjp reads the same form of set
 * (BAD_REQUEST by name when it reads a set the launch did not, or none), its
 * map and count slots take no link and are bound to the launch's own planes,
 * which the tape keeps as they were at the launch like any plane a vjp reads by
 * value. In a graph on a DEVICE context this is NOT_WRITTEN by name.
 *
 * ``vjp`` is a unit of the SAME library as the launch: the derived record names
 * its primal by index in its own library's table, so a vjp of another library
 * has no identity to check and is refused. Put a kernel and its vjp in one
 * library bundle. */
struct eg_node_vjp {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    int32_t launch;  /**< the 0-based ordinal of the recorded ``eg_launch`` this vjp reverses */
    eg_unit* vjp;  /**< the vjp unit, of the same library as the launch's unit*/
};

/** INPUT to ``eg_record_end``. */
struct eg_record_end_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;                    /**< EG_RECORD_DIFF, or 0 */
    int32_t n_vjps;                    /**< EG_RECORD_DIFF: one per recorded launch a gradient flows through */
    int32_t reserved0;  /**< reserved: 0 on input, written 0 on output */
    const struct eg_node_vjp* vjps;  /**< n_vjps entries, or NULL */
    int32_t n_constants; /**< EG_RECORD_DIFF: the entries of ``constants`` */
    int32_t reserved1;  /**< reserved: 0 on input, written 0 on output */
    const int32_t* constants; /**< the launches held constant, see below */
};

/** ``eg_record_end_desc.constants``: launch ordinals (as
 * ``eg_node_vjp.launch``) that run in the forward pass and that the reverse
 * does not differentiate, a constant of the forward pass as a step size a
 * controller picks is. What a constant launch READS receives no adjoint from it
 * and is not kept for it. What it WRITES: the adjoint that reaches a plane it
 * stores is dropped, and the store ends it as for any overwrite, so the earlier
 * writers of that plane and its value before the graph get nothing through it;
 * a launch that only adds into a plane (a zeroed slot) passes the adjoint on to
 * them as any adding launch does. The adjoint at its output is still what a
 * caller asks of that plane at its last write. A launch that may leave elements
 * of a plane it stores as they were is refused NOT_WRITTEN by
 * ``eg_graph_reverse`` where those elements' adjoint matters. A launch listed
 * here and in ``vjps``, an ordinal out of range or listed twice, or a list
 * without EG_RECORD_DIFF is BAD_REQUEST. A DEVICE graph takes the list as a
 * host graph does.
 * ``eg_graph_reverse_desc.value_launches`` cannot name a constant launch
 * (BAD_REQUEST). A launch in neither list is refused by
 * ``eg_graph_reverse`` where a gradient flows through it. */

/** End recording; ``*out`` replays it. ``desc`` NULL: a plain graph. With
 * EG_RECORD_DIFF every recorded call must be an
 *  ``eg_launch`` on a plan with no index-set or active-set unit (a SEGMENTED,
 * dispatch or cell unit and a unit with companion planes are taken, the last
 * outside a WHILE body; a DEVICE graph also refuses a SEGMENTED unit), an ``eg_copy``, ``eg_reduce``, ``eg_fft_run`` or
 *  ``eg_gemm_run``, an ``eg_run`` of an EG_RUN_RECORD runner (refine or not),
 * or a fork, an IF, IF_ELSE or SWITCH around them, or a WHILE around the
 * others; these are the leaves. The reverse runs over the leaves in reverse
 * recording order; fork, branch, join and wait are structure only. What each
 * kind reverses to (the door makes these transposes at this call, with no
 * ``eg_node_vjp``, on the target of the graph, and frees them with it): a copy
 * copies the adjoint of its target back into the adjoint of its source (a
 * source that is not a float plane has no adjoint); a 1-D sum reduce gives
 *  every sample the adjoint of the sum; a transform of any kind, norm and
 * direction applies its adjoint transform (the Hermitian weights of a real kind
 * and the norm swap included) to the adjoint of its output; a product gives A
 * the adjoint of C times op(B) transposed, B op(A) transposed times the adjoint
 * of C, and, when it accumulates, passes the adjoint of C on to C's earlier
 * value (the three products run as the forward does: the reference loop on the
 * host, cuBLAS on a device). A run is reversed by ``eg_reverse`` of its runner,
 * seeded with the adjoints of the state planes the run overwrote and giving
 * gradients for every plane it reads; the adjoint of a state plane is then the
 * run's gradient of that state (the run replaced it), those of the other planes
 * it reads gain the run's gradients, and a plane with no link gets none. The
 * runner's record is reversed once per ``eg_graph_launch``; its own memory
 * passes are in its ``eg_runner_figures``. A plane a run only reads must not be
 * overwritten by a later leaf (NOT_WRITTEN by name). None of these has a
 * scatter-add. A real sum scan gives the adjoint of ``in`` the suffix scan of
 * the adjoint of ``out`` (inclusive stays inclusive, exclusive stays
 * exclusive); a real minimum or maximum scan gives the adjoint of ``out[i]`` to
 * the running winner of i, the lowest index among equals, each winner receiving
 * one run summed in sample order; a 1-D minimum or maximum reduce gives the
 * adjoint of the value to the sample it chose (the lowest among equals, none for
 * a column of NaN), found again over the values it read; a reorder scatters the
 * adjoint of every real plane through the ``order`` it ran with (an ``order`` a
 * later leaf overwrites is copied first, as any int plane a reverse reads). A
 * sort, a compaction and a mask reduce (any, all) are integer leaves: they are
 * accepted and no adjoint flows through them. A scan or reorder inside a WHILE,
 * and any of these transposes on a device recording, are NOT_WRITTEN by name.
 *  A 2-D or companion float reduce is NOT_WRITTEN with "eagle does not pull
 * back yet; only a 1-D op='sum' reduce reverses" (without "op='sum' " for a
 * minimum or maximum); a run of a runner made without EG_RUN_RECORD NOT_WRITTEN
 * with "the run of runner k in a DIFF recording needs EG_RUN_RECORD to be
 * reversed", the same runner run twice BAD_REQUEST ending "record the second
 * run with a second runner", a run inside a WHILE NOT_WRITTEN with "a phase
 * count must be static: unroll the phases into the graph". The text after the
 *  call's name is the same on every target, for the caller to carry unchanged.
 * A device recording refuses a call that runs on the host (a host plan, the
 * copy or reduce of host planes, the run of a host runner) NOT_WRITTEN by name.
 * Each replay saves what every conditional's test saw
 *  (``cell[cell_index]`` and the baseline element) and a leaf under an arm
 * takes part in the reverse only if that arm ran, decided from the saved values
 * with NEGATE applied, never from the live cells. A WHILE needs ``max_iters``
 * of 1 or more (0 is refused: the cap bounds the tape); the tape plans its body
 * unrolled ``max_iters`` times, each copy running only if its iteration did.
 *  The planes the later leaves overwrite are copied at each ``eg_graph_launch``
 * just before the overwriting leaf, so the reverse reads what each leaf read;
 * that memory is allocated here (FAULT by name when it cannot be). A WHILE
 * keeps the planes its body writes only at the start of every ``w``-th
 * iteration, ``w = min(max_iters, clamp(ceil(sqrt(max_iters)), 16, 1024))``,
 * and the reverse rebuilds each window's states on private copies by
 * re-launching the body's plans, newest window first: the tape holds
 *  ``ceil(max_iters / w) + w`` states of those planes instead of ``max_iters``,
 * and the gradient is the unrolled plan's. One
 *  ``eg_node_vjp`` per ``eg_launch`` ordinal serves every unrolled copy of it.
 * Status: OK; BAD_REQUEST (not recording, a conditional or fork open, a vjp
 * whose links the launch cannot satisfy, two names of one plane in a node
 * other than two EG_SLOT_ZEROED slots of a launch,
 * overlapping planes); NOT_WRITTEN (a node or unit the reverse does not cover);
 * FAULT (capture failed; a snapshot buffer not allocated). */
eg_status eg_record_end(eg_ctx* ctx, const struct eg_record_end_desc* desc, eg_graph** out);

/** Replay a recorded graph once. A plan rebound (``eg_bind``, ``eg_clear``)
 * outside a recording is read at its new binding by the next replay of a plain
 * graph, host and device, with no re-record; a graph ended with EG_RECORD_DIFF
 * refuses it (its tape holds the planes it was recorded with). Status: OK;
 * BAD_REQUEST (a rebound plan of an EG_RECORD_DIFF graph); FAULT (also a
 * failure a host node of an earlier replay kept, see ``eg_record_begin``). */
eg_status eg_graph_launch(eg_ctx* ctx, eg_graph* graph);

/** ``eg_graph_reverse_desc.flags``: refuse a gradient that is not bit-reproducible (see ``bitwise``) instead of reporting it. */
#define EG_REVERSE_STRICT (1u << 0)

/** INPUT to ``eg_graph_reverse``. Planes are matched by handle, not by slot: graph planes are shared across nodes. */
struct eg_graph_reverse_desc {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags;                    /**< EG_REVERSE_STRICT, or 0 */
    int32_t n_seeds;  /**< entries of ``outputs`` and ``seeds`` */
    int32_t reserved0;  /**< reserved: 0 on input, written 0 on output */
    eg_plane* const* outputs;          /**< planes written by the graph */
    eg_plane* const* seeds;            /**< dJ/d(outputs[i]), one value per element; an output with no seed has cotangent zero */
    int32_t n_grads;  /**< entries of ``inputs`` and ``grads`` */
    int32_t reserved1;  /**< reserved: 0 on input, written 0 on output */
    eg_plane* const* inputs; /**< planes the graph reads, or only adds into,
                                before anything stores them (their gradient is at
                                the graph's start); or a float plane the graph
                                stores before anything reads it: its gradient is
                                the adjoint the reverse holds on reaching the
                                launch that stored it LAST (one that ran), the
                                cotangent with respect to the value later
                                launches read, the seed on that plane included */
    eg_plane* const* grads;            /**< dJ/d(inputs[i]) is written into grads[i]; an input not listed gets nothing */
    uint8_t* bitwise;                  /**< OUT, ``n_grads`` entries, or NULL: 1 when no cross-sample scatter-add feeds grads[i], else 0 */
    int32_t* passes;                   /**< OUT, or NULL: the memory passes the reverse ran in; 1 (a graph has no memory budget) */
    int32_t n_value_grads; /**< the by-value parameters whose gradient is asked,
                              one entry per launch that reads each */
    int32_t reserved2;  /**< reserved: 0 on input, written 0 on output */
    const int32_t* value_launches; /**< the launch ordinal of entry i, as
                                      ``eg_node_vjp.launch`` counts launches */
    const int32_t* value_slots;    /**< the by-value (uniform) slot of that
                                      launch's unit that entry i names */
    eg_plane* const*
        value_grads; /**< dJ/d(that parameter) is written into the one-element
                        float plane value_grads[i], of the unit's real width:
                        the sum over the samples and over every run of the
                        launch (a WHILE body, an arm). Entries that name one
                        plane add, in leaf order: one parameter that several
                        launches read is asked with one plane. A launch with no
                        vjp, or whose vjp states no gradient of the slot, is
                        refused by name. */
    uint8_t* value_bitwise; /**< OUT, ``n_value_grads`` entries, or NULL: as
                               ``bitwise``, for the entry's launch */
};

/** Reverse the graph's LAST ``eg_graph_launch``, eagerly on the host. The door
 * counts no launches of a graph: after two launches the reverse is the
 * second's, and telling a caller's record of the first from it is the caller's.
 * The sum over samples of a shared parameter's gradient (a reduced GRAD link)
 * is always the compensated pair in sample order, on the host and on a device:
 * the same bits on every run, every thread count and both targets, so there is
 * no policy member and such a gradient is bitwise. A gradient is not bitwise
 * when a cross-sample scatter-add feeds it: a vjp slot that is a zeroed
 * PLANE_OUT taints the adjoint it writes, and the taint passes through every
 * earlier leaf that reads a tainted adjoint, through arms and WHILE copies;
 * ``bitwise[i]`` is then 0, and under EG_REVERSE_STRICT the call is refused by
 * name (the input and the launch ordinal of the tainting vjp) before any
 * gradient is written. An input that is not a float plane is refused by name.
 * Leaves run in reverse order (see ``eg_record_end``); a leaf that did not run,
 * an arm not taken or a WHILE iteration that did not happen, is the identity:
 * what it would write keeps its adjoint for the earlier writer or the input
 * plane, and it adds nothing to what it only reads. A leaf only adds into a
 * plane through a launch's EG_SLOT_ZEROED slot or an EG_GEMM_ACCUMULATE
 * product: the plane's adjoint passes such a leaf to the earlier writers; every
 * other write of a leaf ends it. A plane read by several leaves gets its
 * adjoints summed in leaf order, the seed (or what a later adding leaf passed
 * on) first. The caller's promise: no plane the record reads live was changed
 * since that launch, except through the graph's own plans (which the door
 * checks: see below). Status: OK; BAD_REQUEST (graph not ended with
 * EG_RECORD_DIFF, never launched, a call while recording, a plan of the graph
 * rebound (eg_bind, eg_clear) or launched outside the graph since its last
 * launch, a launch with a gradient flowing through it and no vjp, a seed or
 * gradient plane that does not match or is not contiguous); NOT_WRITTEN (a
 * device context or graph). */
eg_status eg_graph_reverse(eg_ctx* ctx, eg_graph* graph, const struct eg_graph_reverse_desc* desc);

/** What a node of a graph description is. */
typedef int32_t eg_gnode_kind;
#define EG_GNODE_LAUNCH 0  /**< ``eg_launch`` */
#define EG_GNODE_RUN 1     /**< ``eg_run`` */
#define EG_GNODE_REDUCE 2  /**< ``eg_reduce`` */
#define EG_GNODE_COPY 3    /**< ``eg_copy`` */
#define EG_GNODE_FFT 4     /**< ``eg_fft_run`` */
#define EG_GNODE_GEMM 5    /**< ``eg_gemm_run`` */
#define EG_GNODE_COND 6    /**< a conditional's test: it reads its cell and baseline */
#define EG_GNODE_ARM 7     /**< one arm of a conditional */
#define EG_GNODE_FORK 8    /**< ``eg_record_fork_begin`` */
#define EG_GNODE_BRANCH 9  /**< one branch of a fork */
#define EG_GNODE_JOIN 10   /**< ``eg_record_fork_end``: what the next node waits for */
#define EG_GNODE_WAIT 11   /**< ``eg_record_wait`` */
#define EG_GNODE_HOST 12   /**< ``eg_host_call``: ``unit`` is the host node's name, the planes are the declared ones */

#define EG_GNODE_SCAN 13   /**< ``eg_scan``: reads ``in``, writes ``out`` */
#define EG_GNODE_COMPACT 14 /**< ``eg_compact``: reads ``keep``, writes ``kept`` and ``count`` */
#define EG_GNODE_ORDER                                                         \
    15 /**< ``eg_order_by_key``: reads ``keys``, writes ``order`` and          \
          ``starts`` */
#define EG_GNODE_REORDER                                                       \
    16 /**< ``eg_reorder``: reads ``order``, reads and writes every plane */
#define EG_GNODE_CHILD                                                         \
    17 /**< ``eg_record_child_graph``: ``unit`` is its name, the planes are    \
          the declared ones; side DEVICE */

/** What an edge of a graph description is. */
typedef int32_t eg_gedge_kind;
#define EG_GEDGE_RAW 0   /**< the later node reads what the earlier wrote (derived from the planes) */
#define EG_GEDGE_WAR 1   /**< the later node overwrites what the earlier read */
#define EG_GEDGE_WAW 2   /**< both write the plane */
#define EG_GEDGE_WAIT 3  /**< a writer to the ``eg_record_wait`` node that names its plane */
#define EG_GEDGE_JOIN 4  /**< a node of a fork to its join */
#define EG_GEDGE_ORDER 5 /**< recording order the replay keeps without a hazard: a container to its content, a wait to what follows it in its branch, a join to the next node */

/** One node of a graph description. ``planes``, ``access`` and ``slot`` hold ``n_planes`` entries. */
struct eg_graph_node {
    uint32_t struct_size;  /**< ``sizeof`` of this struct, written by the library */
    eg_gnode_kind kind;  /**< EG_GNODE_* */
    int32_t parent;       /**< the enclosing node: an ARM's COND, a BRANCH's FORK, else the ARM or BRANCH the call was recorded in; -1 at top level */
    int32_t level;        /**< the schedule level: nodes of one level may run at the same time */
    int32_t arm;          /**< ARM: its index; COND: its ``eg_cond_kind``; else -1 */
    int32_t n_planes;     /**< the planes the node reads or writes (a plane bound to two slots appears twice) */
    const char* unit;     /**< LAUNCH: the unit's name; RUN: the first plan's unit name; HOST: the host node's name; else NULL */
    eg_plane* const* planes;  /**< n_planes planes */
    const uint8_t* access;  /**< per plane: 1 read, 2 write, 3 both */
    const int32_t* slot;    /**< per plane: the unit slot of a LAUNCH, else -1 */
    uint32_t cond_flags;    /**< COND: the ``eg_cond_desc.flags`` it was opened with (EG_COND_NEGATE) */
    int32_t has_baseline;   /**< COND: 1 when its test compares with a baseline plane (the second plane), else 0 */
    int64_t max_iters;      /**< COND: the WHILE cap, 0 for none */
    int64_t cell_index;     /**< COND: the element of the cell the test reads */
    int32_t n_plans;        /**< RUN: the plans of the runner (``unit`` is the first plan's unit name) */
    int32_t launch;         /**< LAUNCH: its ordinal among the ``eg_launch`` calls of the recording, the number ``eg_node_vjp.launch`` takes; else -1 */
    const char* const* plane_names;       /**< per plane: the unit slot's name of a LAUNCH or RUN, else the part the call gives the plane ("src", "dst", "in", "out", "cell", ...) */
    const uint32_t* plane_dtype;          /**< per plane: the element type as DLPack states it, ``code | bits << 8 | lanes << 16`` */
    const int32_t* plane_ndim;            /**< per plane: its number of axes */
    const int64_t* const* plane_shape;    /**< per plane: its ``ndim`` extents. A unit's plane is samples-last: its per-sample shape is every axis but the last */
    int32_t side;                         /**< EG_GSIDE_* */
    int32_t reserved0;  /**< reserved: written 0 */
    int64_t n_samples;                    /**< a LAUNCH or RUN that side HOST runs: the samples of its plan the host runtime covers; else 0 */
};

/** Where a node of a graph description runs (``eg_graph_node.side``). A call runs on the host when every plane it touches is host memory
 *  (a host plan's launch, a host node, a copy or reduce of host planes); a call with a device plane runs on the device, including a copy between
 *  host and device (it is queued on the stream). A graph can mix both: a device recording holds the host calls as host steps between its captures. */
#define EG_GSIDE_NONE (-1)  /**< a node that only gives structure: a fork, a branch, a join, a wait, an arm */
#define EG_GSIDE_DEVICE 0
#define EG_GSIDE_HOST 1

/** One edge of a graph description: ``from`` must finish before ``to`` starts. ``plane`` is NULL for JOIN and ORDER. */
struct eg_graph_edge {
    uint32_t struct_size;  /**< ``sizeof`` of this struct, written by the library */
    int32_t from; /**< node index: this node finishes before ``to`` starts */
    int32_t to;   /**< node index: this node starts after ``from`` finishes */
    eg_gedge_kind kind;  /**< EG_GEDGE_* */
    int32_t from_slot; /**< the unit slot the hazard leaves ``from`` through, -1
                          for a node that is not a launch */
    int32_t to_slot; /**< the unit slot the hazard enters ``to`` through, -1 for
                        a node that is not a launch */
    eg_plane* plane;  /**< the plane the hazard is on, or NULL for JOIN and ORDER */
};

/** OUTPUT of ``eg_graph_describe``. */
struct eg_graph_description {
    uint32_t struct_size;  /**< ``sizeof`` of this struct as the caller built it; any other value is refused */
    uint32_t flags; /**< EG_RECORD_DIFF when the graph was ended so;
                       EG_DESCRIBE_RECORDING when it describes a recording still
                       open; else 0 */
    int32_t n_nodes;  /**< entries of ``nodes`` */
    int32_t reserved0;  /**< reserved: written 0 */
    const struct eg_graph_node* nodes;     /**< recording order: a node's parent and every edge point to lower indices */
    int32_t n_edges;  /**< entries of ``edges`` */
    int32_t reserved1;  /**< reserved: written 0 */
    const struct eg_graph_edge* edges;  /**< n_edges edges */
    int32_t n_levels; /**< 0 for an empty graph, else the highest ``level`` plus
                         one; -1 for a recording still open, whose nodes then
                         all have ``level`` -1 */
    int32_t reserved2;  /**< reserved: written 0 */
};

/**
 * Describe a recorded graph for drawing, or the recording still open (``graph``
 * NULL, between ``eg_record_begin`` and ``eg_record_end``): its nodes (a fork,
 * its branches and join, a conditional and its arms, every recorded call), the
 * hazard, wait, join and order edges, and the schedule level of each node (the
 * longest path from a root). The same description is kept for a host and a
 * device graph: the door builds it at record time, it is not read back from a
 * driver. Read-only and callback-free; the arrays are the door's and stay valid
 * until ``eg_graph_free`` of the graph or the next
 * ``eg_graph_describe`` of it, so a caller copies what it keeps. Node indices
 * are the ordinals a race refusal names. Every node and edge carries its
 * ``struct_size``, the door's ``sizeof``. A host graph replays in recording
 * order, which respects every level. The open recording is described as far as
 * it has gone, nothing is ended or changed by asking: its nodes, and the
 * hazard, wait, join and order edges the planes they touch give so far (a fork
 * or conditional not yet closed has no join or arm end). What only a built
 * graph states is absent: ``flags`` has EG_DESCRIBE_RECORDING and not
 * EG_RECORD_DIFF, ``n_levels`` and every
 * ``level`` are -1 (the schedule is the replay's), and a graph handle exists
 * for nothing else (``eg_graph_member_nodes``, the switches and the host table
 * refuse a NULL graph). The arrays stay valid until the next description of the
 * recording or until it ends or is aborted. A device context's open recording
 * is described the same way. Status: OK; BAD_REQUEST (a freed or foreign graph;
 * a NULL graph with no recording open; ``out`` NULL or of another
 * ``struct_size``).
 */
eg_status eg_graph_describe(eg_ctx* ctx, const eg_graph* graph, struct eg_graph_description* out);

/**
 * The nodes of a built graph that launch the unit (EG_GNODE_LAUNCH, by unit name) or call the host node (EG_GNODE_HOST, by its name)
 * called ``name``, as node indices of ``eg_graph_describe``, in recording order. Two-call protocol as ``eg_error``: ``*n`` always gets the
 * count; with ``cap`` 0 nothing is written; with ``0 < cap < *n`` the call is refused. Status: OK; BAD_REQUEST (a NULL, freed or foreign
 * graph, ``name`` or ``n`` NULL, a negative or too small capacity).
 */
eg_status eg_graph_member_nodes(eg_ctx* ctx, const eg_graph* graph, const char* name, int32_t cap, int32_t* nodes, int32_t* n);

/**
 * Switching the nodes of a built graph on and off without recording it again. A switched-off node stays in the graph and in its description
 * and is skipped by every later replay, the nodes after it still waiting for the nodes before it. A HOST graph skips the node in its ordered
 * replay. A DEVICE graph clears the driver's enable bit of the node's kernel nodes in the instantiated capture (``cuGraphNodeSetEnabled``),
 * so the switch costs no capture, and survives a rebind of a plan that makes the driver instantiate again. What is switchable:
 *  - host graph: every recorded call (a launch, run, reduce, copy, transform, product, scan, compaction, sort, reorder or host call, at any
 *    depth, also inside an arm, a branch or a WHILE body) of a plain graph;
 *  - device graph: a launch of a plan on the device outside every conditional arm, whose unit is neither split, with cells, grouped nor a
 *    routed product (those launch nodes beyond the plan's own kernels), of a plain graph.
 * A conditional's test and the structure nodes (fork, branch, join, wait, arm) have no work of their own to switch. A graph ended with
 * EG_RECORD_DIFF is never switchable: its reverse replays what it recorded.
 * ``eg_graph_node_toggleable`` writes 1 or 0 to ``*toggleable`` (OK either way); ``eg_graph_node_enabled`` writes the node's state
 * (a device graph reads the driver's bit, 1 for a node that was never switched); ``eg_graph_node_enable`` sets it (``on`` 0 off, else on),
 * and refuses a node that is not toggleable by name: BAD_REQUEST for a structure node, a conditional's test or a node out of range,
 * NOT_WRITTEN for a node of a kind or a graph this build does not switch (the reasons above). Status of all three: also BAD_REQUEST for a
 * NULL, freed or foreign graph and a NULL answer pointer.
 */
eg_status eg_graph_node_toggleable(eg_ctx* ctx, const eg_graph* graph, int32_t node, int32_t* toggleable);
/** Whether graph node ``node`` is switched on, written to ``*on`` (see the group text above for what is switchable). */
eg_status eg_graph_node_enabled(eg_ctx* ctx, const eg_graph* graph, int32_t node, int32_t* on);
/** Switch graph node ``node`` on (``on`` non-zero) or off (0); a switched-off node is skipped by every later replay. */
eg_status eg_graph_node_enable(eg_ctx* ctx, eg_graph* graph, int32_t node, int32_t on);

/**
 * Hand a built graph to another runtime. ``eg_graph_host_table`` writes to
 * ``*table`` the ``eagle_host_table`` of a HOST graph (the type of
 * ``eagle/plugin/graph_handoff.h``: its first member is the entry
 * ``eagle_host_table_run``, which runs the whole graph once on the calling
 * thread: one thread calls it, and a caller with a team of threads gives each
 * its own sample range through ``eagle_host_table_run_range``; every thread of
 * a team that calls ``eagle_host_table_run`` makes a whole run of its own over
 * the same arrays at once, a data race the table does not detect). Every
 * thread that runs host bodies of either entry holds the scratch they need;
 * when one cannot reserve it the entry returns EAGLE_HOST_TABLE_NO_SCRATCH and
 * nothing runs; when one has less stack left than the bodies need, or its
 * stack cannot be measured, it returns EAGLE_HOST_TABLE_THREAD_STACK and
 * nothing runs. The table holds the graph's
 * launches in recording order, one barrier after each, over the tiles of their
 * plans. Only a graph of launches of HOST_TEAM plans of plain units (no stages,
 * segments, groups, class dispatch, cells, checks or live count) has one: any
 * other node is refused NOT_WRITTEN by name, as is a graph ended with
 * EG_RECORD_DIFF. The table snapshots the plans' bindings: a ``eg_bind`` or
 * ``eg_clear`` on one of them makes it stale, ``eagle_host_table_run`` then
 * returns EAGLE_HOST_TABLE_STALE and runs nothing, and the next
 * ``eg_graph_host_table`` makes a new one. A new table frees the arrays of the
 * graph's stale tables and keeps their heads: a stale pointer answers
 * EAGLE_HOST_TABLE_STALE as long as the graph lives.
 * ``eagle_host_table_run_range`` runs the samples [base, base + count) on the
 * calling thread when the table's launches read and write only their own
 * samples' rows, decided once when the table is made from each unit's record
 * and the planes its launches bind. It returns
 * EAGLE_HOST_TABLE_NOT_SAMPLE_LOCAL and runs nothing when a unit writes other
 * samples' rows (CROSS_SAMPLE_WRITE) or has a ZEROED slot; when a plane a
 * launch writes overlaps a plane bound to a LOOKUP or WIDE_IN slot, or to a
 * SHARED, PARAM_PLANE or GATHER slot, of any launch; when two overlapping
 * planes, one of them written, are not the same view bound to per-sample slots;
 * or when the launches count different samples. A rebinding (``eg_bind``,
 * ``eg_clear``) of any plan of the context first closes the context's gate to
 * new runs, which return EAGLE_HOST_TABLE_STALE (``eg_graph_host_table`` then
 * hands back the same table while it is not stale), and waits only for the runs
 * already inside. The caller's obligations, not checked: concurrent
 * ``run_range`` calls name disjoint ranges; no ``run`` of a table while a
 * ``run_range`` of it runs; no ``eg_launch``, ``eg_graph_launch`` or
 * ``eg_reverse`` of a plan the table runs while a run of the table is inside;
 * no ``eg_graph_free`` of the graph while a run of its table is inside.
 * ``eg_graph_driver_graph`` writes to ``*handle`` the ``CUgraph`` of a DEVICE
 * graph that is one capture (a run of a runner or a host call splits a
 * recording into steps: refused NOT_WRITTEN by name). The handle is borrowed:
 * valid while the graph lives, to be added to another CUDA graph as a child
 * node (which copies it); the graph must outlive what runs the copy, whose host
 * nodes hold the graph's references. Status of both: OK; BAD_REQUEST (a NULL,
 * freed or foreign graph, a NULL answer pointer, the other side's graph).
 */
eg_status eg_graph_host_table(eg_ctx* ctx, eg_graph* graph, const void** table);
/** The CUDA graph of a device graph, written to ``*handle`` (see the group text above for ownership and refusals). */
eg_status eg_graph_driver_graph(eg_ctx* ctx, const eg_graph* graph, uint64_t* handle);

/** Free a graph. NULL-safe. */
eg_status eg_graph_free(eg_ctx* ctx, eg_graph* graph);

/* ======================================================================== */
/* DEVICE GROUP (declarations; behaviour mapped onto eagle-backend/1)       */
/* ======================================================================== */

/*
 * Device-group calls without a device. In a door built WITHOUT the device
 * group every call below returns EG_NOT_WRITTEN ("the device group is not
 * built"), except ``eg_sync``, which is EG_OK (nothing to wait for), and
 * ``eg_device_count``, which is EG_OK with 0. In a door built WITH it, on a
 * host context (made without EG_CTX_DEVICE): ``eg_sync`` is EG_OK,
 * ``eg_stream_use`` is EG_BAD_REQUEST ("host-only context": it has no
 * stream), ``eg_stream_new``, ``eg_stream_free`` and ``eg_stream_sync`` are
 * EG_BAD_REQUEST ("host-only context: it has one queue") in either build,
 * ``eg_device_count`` and ``eg_device_props`` answer, and
 * ``eg_stream_blocked`` answers EG_STREAM_FREE (in a door built without the device group too).
 */

/** Number of devices the driver sees (seam ``device_count``): 0, with EG_OK, when the driver library cannot be
 *  opened or ``cuInit`` reports no device, and in a door built without the device group. Any context answers.
 *  Status: OK; BAD_REQUEST (``count`` NULL); FAULT (a driver that failed after it opened). */
eg_status eg_device_count(eg_ctx* ctx, int32_t* count);

/** Properties of device ``device`` (an ordinal below eg_device_count; seam
 * ``device_props``), read from the driver; any context answers for any device.
 * ``out`` is an OUTPUT struct (RULES above). Status: OK; BAD_REQUEST (``out``
 * NULL or of another ``struct_size``, an ordinal the driver does not see, no
 * driver); NOT_WRITTEN (a door built without the device group); FAULT (a driver
 * that failed after it opened). */
eg_status eg_device_props(eg_ctx* ctx, int32_t device, struct eg_device_props* out);

/** The raw stream that is the device driver's default stream (CUDA's legacy
 * default stream, ``CU_STREAM_LEGACY``): the queue a caller means when its
 * framework names none, and the context's own stream: what is launched with no
 * stream in scope is ordered with the work CuPy and PyTorch queue there, with
 * no host wait. Passed to ``eg_stream_use`` like any raw stream; 0 names the
 * same queue. While a CUDA stream capture of a blocking stream of the device is
 * open, by any thread, the driver takes no work on this queue and gives the
 * capture up when work is tried: with this queue in scope, every call that
 * queues work or waits is refused BAD_REQUEST naming the capture, before the
 * driver is asked, and the capture goes on. A free is never refused: it is held
 *  and done by the first later call of any context that queues work once the
 * capture has ended. A call that queues work (a launch, run, copy, reduce,
 * scan, compaction, order, reorder, transform or product, a plan's or runner's
 *  run or reset, ``eg_reverse``, a graph's launch or reverse, a clear, an index
 * count, a bind that makes or zeroes what a plan owns beside the array, a host
 * call, an event's record or wait) or waits for the stream in scope
 * (``eg_sync``, ``eg_stream_sync``) on a device context with no recording of
 * its own open is refused BAD_REQUEST, before the driver is asked, also when
 * the stream in scope is itself captured (EG_STREAM_CAPTURED) or a capture
 * blocks the queue it orders with (EG_STREAM_BESIDE_CAPTURE), and the capture
 * goes on: ``<call>: the stream in scope is being captured (or a capture blocks
 * the queue it orders with), and work queued now would end that capture or run
 * outside it; end the capture first, or add the graph's driver graph to it as a
 * child graph``. With no capture in the way, or one the door cannot see, a call
 * runs as it does with no capture open, and the capture goes on. What the door
 * cannot do for a capture:
 *   - one that another thread opens between the door's question and the work it
 * queues is ended by that work;
 *   - in a context that planned a matrix product, ``eg_ctx_free``, and
 * ``eg_stream_free`` of a stream that was in scope, end a capture of a
 * non-blocking stream: the vendor library waits for the whole device, and the
 * driver does not show such a capture here;
 *   - a free held back does not wait for what a non-blocking stream ran before
 * its own capture began. */
#define EG_STREAM_DRIVER_DEFAULT 1

/** Make ``stream`` (a raw stream of the context's device, 0: the context's
 *  own, which is the driver's default stream) the context's stream scope
 *  (seam ``stream_create`` over an external stream).
 *  Device memory eagle makes while a stream is in scope is released on that
 *  stream, after the work queued there: the caller keeps a stream it passed
 *  alive until every plane and plan made while it was in scope is freed. */
eg_status eg_stream_use(eg_ctx* ctx, uint64_t stream);

/** Make a queue the library owns on the device named by the text ``device`` (for example "cuda:0"; NULL or "": the
 *  context's default device) and give its opaque 64-bit handle in ``*stream``. The text is read by the backend library,
 *  not by the caller. The handle is the library's own and is not a driver stream: pass it to ``eg_stream_use`` to put
 *  work on it, to ``eg_stream_sync`` to wait for it, and to ``eg_stream_free`` to release it. The caller owns the handle
 *  and frees it once; freeing it is the only end of its life. A stream a caller made itself is never passed here: it is
 *  adopted by handing its raw handle to ``eg_stream_use``, and it stays the caller's.
 *  Status: OK; BAD_REQUEST (``stream`` NULL, a text that names no device of the backend, a host-only context: "host-only
 *  context: it has one queue"); NOT_WRITTEN (a device context of a library that has not written it). */
eg_status eg_stream_new(eg_ctx* ctx, const char* device, uint64_t* stream);

/** Release a queue ``eg_stream_new`` made, after the work queued on it. Every thread that has it in scope has the context's
 *  own stream in scope again. The handle is dead on return. Status: OK; BAD_REQUEST (a handle the context did not make or
 *  already freed, an open capture of a blocking stream, which the wait would end, a host-only context: "host-only context:
 *  it has one queue"); NOT_WRITTEN (as ``eg_stream_new``). */
eg_status eg_stream_free(eg_ctx* ctx, uint64_t stream);

/** Block until every node queued on ``stream`` (a handle of ``eg_stream_new``, or a raw stream adopted with
 *  ``eg_stream_use``) has run; other streams are not waited for (``eg_sync`` waits for all). Status: OK; BAD_REQUEST (a
 *  handle the context does not know, the driver's default stream beside an open capture of a blocking stream, a host-only
 *  context: "host-only context: it has one queue"); FAULT (the failure a host node of a device graph kept while the stream
 *  ran, as ``eg_sync``); NOT_WRITTEN (as ``eg_stream_new``). */
eg_status eg_stream_sync(eg_ctx* ctx, uint64_t stream);

/** @name The answers of ``eg_stream_blocked`` for the calling thread's stream in scope. */
#define EG_STREAM_FREE 0           /**< no capture is in its way */
#define EG_STREAM_BLOCKED 1        /**< it is the driver's default stream, which takes no work: a call that queues work or waits
                                      is refused (see EG_STREAM_DRIVER_DEFAULT) */
#define EG_STREAM_CAPTURED                                                     \
    2 /**< it is itself under capture: a call that queues work is refused, the \
         capture goes on */
#define EG_STREAM_BESIDE_CAPTURE 3 /**< it takes work, but the driver's default stream does not, so its work cannot be ordered
                                      behind work queued there */

/** Whether a CUDA stream capture, opened by any thread, is in the way of the calling thread's stream in scope: ``*blocked`` is
 *  one of the four EG_STREAM_ answers above. A caller that is about to ask another library to order its work with this stream
 *  asks first: with any answer but EG_STREAM_FREE that library's call may end the capture. Asking queues nothing and leaves the
 *  capture whole. The answer is of this moment: a capture may open after it. It is EG_STREAM_FREE in a recording of the door,
 *  whose work goes to a stream of its own, and beside a capture of a non-blocking stream that is not in scope, which the driver
 *  does not show here. Status: OK; BAD_REQUEST (``blocked`` NULL). */
eg_status eg_stream_blocked(eg_ctx* ctx, int32_t* blocked);

/** Block until every stream of the context is idle: the driver's default stream, each queue of ``eg_stream_new`` and the
 *  caller's stream in scope (seam ``stream_synchronize``). Status: OK; BAD_REQUEST (an open capture of a blocking stream,
 *  whatever stream is in scope: the wait covers the driver's default stream); FAULT (also the failure a host
 *  node of a device graph kept while the stream ran, see ``eg_record_begin``). */
eg_status eg_sync(eg_ctx* ctx);

/** Make an event, not yet recorded, into ``*out``. The caller owns it and frees it once with ``eg_event_free``. An event
 *  is a mark of the eager level: it is not a node of a recording, and ``eg_event_record``, ``eg_event_wait`` and
 *  ``eg_event_elapsed`` refuse a context that is recording (inside one, order is ``eg_record_wait``). Status: OK;
 *  BAD_REQUEST (``out`` NULL); NOT_WRITTEN (a device context of a library that has not written events). */
eg_status eg_event_new(eg_ctx* ctx, eg_event** out);

/** Free an event, after the work it marks has been reached. NULL-safe. Status: OK; BAD_REQUEST (an event the context did not
 *  make or already freed); NOT_WRITTEN (as ``eg_event_new``). */
eg_status eg_event_free(eg_ctx* ctx, eg_event* event);

/** Mark the stream in scope: the event is reached when that stream has run everything queued on it before this call, and
 *  records the time of that moment. Recording an event again moves the mark. On a host context the queue is the calling
 *  thread's own, so the mark is reached at once and the time stamped is the call's, read from a steady clock. Status: OK;
 *  BAD_REQUEST (a NULL, freed or foreign event, a context that is recording); NOT_WRITTEN (as ``eg_event_new``). */
eg_status eg_event_record(eg_ctx* ctx, eg_event* event);

/** Make the stream in scope wait, at this point of its queue, until ``event`` is reached; nothing the caller does on the
 *  host waits. An event never recorded is refused by name (waiting for it would never end). On a host context the mark was
 *  reached when it was recorded, so this returns at once. Status: OK; BAD_REQUEST (a NULL, freed or foreign event, an
 *  event never recorded, a context that is recording); NOT_WRITTEN (as ``eg_event_new``). */
eg_status eg_event_wait(eg_ctx* ctx, eg_event* event);

/** The time in milliseconds from the mark of ``start`` to the mark of ``stop`` into ``*ms``; negative when ``stop`` was
 *  reached first. It waits for both marks to be reached (the caller's thread blocks), so the value is always final. Both
 *  events must have been recorded: one never recorded is refused by name. Status: OK; BAD_REQUEST (``ms`` NULL, a NULL,
 *  freed or foreign event, an event never recorded, a context that is recording); NOT_WRITTEN (as ``eg_event_new``). */
eg_status eg_event_elapsed(eg_ctx* ctx, const eg_event* start, const eg_event* stop, double* ms);

#ifdef __cplusplus
}
#endif

#endif /* EG_DOOR_H */
