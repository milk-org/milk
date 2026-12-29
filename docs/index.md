---
render_macros: true
---

<div class="md-hero" markdown>

# MILK & CACAO

<p class="md-hero__tagline" markdown="span">
<b>CACAO - The Compute And Control for Adaptive Optics
[:fontawesome-brands-github: cacao-org/cacao](https://github.com/cacao-org/cacao/tree/{{ repo_branch }})</b><br>

A high-performance, free, open-source, community-centric and R&D-oriented RTC suite for adaptive optics systems.<br><br>

<b>MILK - Modular Image Library Toolkit
[:fontawesome-brands-github: milk-org/milk](<https://github.com/milk-org/milk/tree/{{ repo_branch }}>)</b><br>
A core infrastructure for orchestrating real-time pipelines, between zero-copy shared memory tensors and a rich library of data processing units.

</p>

</div>

`milk` orchestrates many small compute units that communicate through zero-copy shared memory
tensors, enabling microsecond-latency data pipelines. The three pillars — **ImageStreamIO**,
**FPS**, and **processinfo** — live entirely in `/dev/shm/`.

______________________________________________________________________

<!-- A block comment

Maybe I want to start with 4 cards for 1st visitors

Clone & Install
MILK pipelines explained
Adaptive Optics with CACAO (an intro page with showcases)
CACAO full (basic) loop deploy tutorial
Run and inspect your first AO loop: useful tooling

Who might you be?
- A user of MILK/CACAO -- inspecting data flow, understanding pipelines, AO-centric knowledge.
- A extension developer -- Module templates, etc
- A core developer -- Coding standards, internal craziness, library layers, API references
- A maintainer -- I need to know about the geeky stuff, project management, release cycle, future avenues !

-->

## :rocket: Getting Started

<!-- prettier-ignore-start -->

<div class="grid cards" markdown>

- :material-download-circle:{ .lg .middle } **Install**

    ______________________________________________________________________

    Clone, build, and configure the milk framework.

    [⮕ Installation](quickstart/compile.md)

- :material-layers-outline:{ .lg .middle } **Build Tiers**

    ______________________________________________________________________

    Engine → Core → Full: compile only what you need.

    [⮕ Build tiers](quickstart/build_tiers.md)

- :material-pipe:{ .lg .middle } **Pipelines**

    ______________________________________________________________________

    Deploy and operate sets of compute units from one configuration.

    [⮕ moka](moka/moka.md) · [⮕ moka Tutorial](quickstart/moka_tutorial.md)

- :material-help-circle-outline:{ .lg .middle } **FAQ**

    ______________________________________________________________________

    Common issues with builds, SHM, FPS, and CLI.

    [⮕ FAQ & Troubleshooting](quickstart/faq.md)

</div>

<!-- prettier-ignore-end -->

<!-- note: prettier comments NEED a blank line just before -->

______________________________________________________________________

## :classical_building: Core Concepts

<!-- prettier-ignore-start -->

<div class="grid cards" markdown>

- :material-memory:{ .lg .middle } **Streams**

    ______________________________________________________________________

    Zero-copy shared memory tensors (`ImageStreamIO`).

    [⮕ Streams](guide/streams.md)

- :material-tune-variant:{ .lg .middle } **FPS**

    ______________________________________________________________________

    Live parameter sync, state control, TUI dashboards.

    [⮕ FPS](guide/fps.md)

- :material-heart-pulse:{ .lg .middle } **Process Info**

    ______________________________________________________________________

    Heartbeat telemetry, loop-rate profiling, health monitoring.

    [⮕ Process Info](guide/procinfo.md)

- :material-sitemap-outline:{ .lg .middle } **Architecture**

    ______________________________________________________________________

    System overview, layered design, data flow diagrams.

    [⮕ Architecture](arch/architecture.md)

</div>

<!-- prettier-ignore-end -->

______________________________________________________________________

## :hammer_and_wrench: Developer Guides

<!-- prettier-ignore-start -->

<div class="grid cards" markdown>

- :material-school-outline:{ .lg .middle } **Tutorial**

    ______________________________________________________________________

    Write your first compute module step by step.

    [⮕ Tutorial](developer/tutorial.md)

- :material-code-braces:{ .lg .middle } **Coding Standards**

    ______________________________________________________________________

    C style, line length, includes, Kernel-Doc.

    [⮕ Coding standards](developer/coding_standards.md)

- :material-puzzle-outline:{ .lg .middle } **Adding Plugins**

    ______________________________________________________________________

    Build modules that compile alongside the core.

    [⮕ Plugins](developer/plugins.md)

- :material-file-tree-outline:{ .lg .middle } **Template Code**

    ______________________________________________________________________

    Walkthrough of the `MILK_RUNNABLE` template in `milk_module_example`.

    [⮕ Compute units](arch/programmers_guide.md#3-writing-a-compute-unit)

</div>

<!-- prettier-ignore-end -->

______________________________________________________________________

## :bar_chart: Operations & Reference

<!-- prettier-ignore-start -->

<div class="grid cards" markdown>

- :material-speedometer:{ .lg .middle } **Performance**

    ______________________________________________________________________

    CPU pinning, RT scheduling, SIMD, BLAS, GPU.

    [⮕ Performance](operations/performance.md)

- :material-chart-line:{ .lg .middle } **PGO & LTO**

    ______________________________________________________________________

    Profile-guided optimization + static link-time optimization for 15–40 % speedup.

    [⮕ PGO & LTO](operations/pgo.md)

- :material-bug-outline:{ .lg .middle } **Debugging**

    ______________________________________________________________________

    GDB, unit output, procinfo diagnostics, common failures.

    [⮕ Debugging](operations/debugging.md)

</div>

<!-- prettier-ignore-end -->

______________________________________________________________________

## :link: More Resources

- **[What's New](whatsnew.md)** — recent features and upgrades
- [CLI Syntax Reference](guide/CLIcore.md) · [Scripting](guide/scripting.md) ·
  [Calculator & Compute Units](guide/calculator.md) · [Sessions](guide/sessions.md) ·
  [C Extensions (`milk_calc_ext.h` & `milk-cc`)](guide/calc_c_extensions.md) ·
  [Stream Slicing](guide/slicing.md) · [FIFO Control](guide/fifo.md) ·
  [Readline Keys](guide/helpreadline.md)
- [milk-CTRL](guide/milk-CTRL.md) · [fpsCTRL Reference](guide/fpsCTRL_reference.md) ·
  [Stream Viewer (`milk-termview`)](guide/termview.md)
- [Scripts Reference](guide/scripts.md) · [pyMilk](guide/pyMilk.md) · [Valkey Integration](guide/valkey.md)
- [Programmer's Guide](arch/programmers_guide.md) · [Dependency Graph](arch/dependency_graph.md) ·
  [Unit Lifecycle](arch/unit_lifecycle.md) · [systemd Services](operations/systemd.md)
- [Dependency System](developer/dependency_system.md) · [Writing Docs](developer/writing_docs.md) ·
  [Developer Tooling](developer/tooling.md) · [Working with Git](developer/WorkingWithGit.md) ·
  [Code Assist Tools](developer/code_assist.md) · [Multiple Versions](developer/multiversion.md)
- [Project Management Operations](maintenance/pm_operations.md) · [Notes for the Future](notes_for_future.md)
