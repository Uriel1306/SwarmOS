# SwarmOS MVES — Development & Architecture Rules

## 1. Architecture & Separation of Concerns
- **Strict Backend / Frontend Decoupling:**
  - `backend/src/` contains the deterministic simulation core, Numba kernels, physics/RF/EKF models, and FastAPI WebSocket/REST layer.
  - `frontend/src/` contains the standalone React + TypeScript + Three.js visualization client.
  - Communication between backend and frontend occurs exclusively via typed REST commands and binary/JSON WebSocket telemetry frames. Never mix UI state logic into simulation modules.
- **Engine vs. Application Seam:**
  - Keep simulation kernels (`@njit` / NumPy) purely functional over flat **Structure of Arrays (SoA)** buffers with explicit `dtype` and array shapes.
  - Perform **zero dynamic memory allocations** inside hot simulation step loops.
  - Keep FastAPI endpoints, file I/O (Parquet/YAML), and CLI runners strictly outside the simulation core.
- **Single Responsibility & Clean Code:**
  - Every function and module must do one thing well. Keep orchestration functions short (under 30 lines where possible).
  - Define explicit Python type hints (`np.ndarray`, `dataclasses`, `Pydantic`) and TypeScript interfaces before implementing core logic.
  - **DRY:** Abstract repeated math helpers, coordinate transforms, or socket parsers into shared utilities.
- **Neutral Academic Terminology:**
  - Use strictly standard civilian aerospace, control theory, and wireless communications naming across all code, enums, state machines, and documentation (e.g., `AUTONOMOUS_CONTINGENCY_HOLD`, `RF_INTERFERENCE`, `LINK_DEGRADATION`).

## 2. Determinism & Scientific Integrity
- **Bit-Exact Reproducibility:**
  - Never use global random generators (`random`, `np.random.seed`, or unseeded generators). All stochastic processes must draw from the deterministic counter-based RNG keyed by `(global_seed, stream_id, tick_index, entity_id)`.
  - Tie-break all discrete events deterministically using a monotonic sequence counter.
- **Datasheet-Grounded Parameters:**
  - Store all physical, RF, and crystal-clock constants in dedicated YAML/config schemas with explicit SI units in variable names (e.g., `tick_period_ns`, `clock_drift_ppm`, `carrier_freq_hz`). Never hardcode magic numbers inside kernels.

## 3. Testing Workflow (Mandatory for Both Stacks)
- **Dedicated Test Suites:**
  - `backend/tests/` (`pytest`): Unit, physics-validation, RF/TDMA, and determinism tests.
  - `frontend/tests/` (`Vitest`): Component rendering, state-store, and WebSocket frame parser tests.
- **Test-After-Core:** Immediately after implementing any core module, you MUST write tests and run the suite via CLI (`pytest` or `npm test`) before moving to the next module. A task is incomplete until all tests pass.
- **Required Coverage per Module:**
  - **Happy Path:** Standard nominal simulation inputs and telemetry frames.
  - **Edge Cases:** Zero/max drones (0 to 64), boundary drift values, total GNSS/RF link loss, empty WebSocket payloads.
  - **Determinism & Physics Checks (Backend):** Verify identical outputs across repeated runs with the same seed, and validate kinematics/RF equations against closed-form analytical solutions.
  - **Isolation:** Mock WebSocket streams in frontend tests and file I/O in backend unit tests.

## 4. Execution & Incremental Delivery Protocol
- **Clean Workspace Hygiene:** Never build on top of stale or discarded architectural drafts. Ensure `docs/` reflects only the active point-mass + FastAPI/React/Three.js specification.
- **Plan Before Coding:** Outline the file tree and module interfaces for the current milestone and get confirmation before generating code.
- **Vertical Slices (No Big-Bang Generation):** Build and verify one milestone at a time:
  1. *Architecture Blueprint* (`docs/swarmos_mves_architecture.md`)
  2. *Core & Point-Mass Kinematics* + `pytest` verification
  3. *RF Channel, Crystal Clock & TDMA* + `pytest` verification
  4. *Sensors, EKF & Distributed Coordination* + `pytest` verification
  5. *FastAPI Server & React/Three.js Client* + `pytest` & `Vitest` verification
- **Self-Review:** Before concluding any milestone, inspect `git status` and diffs to remove dead code, unused imports, or leftover temporary files.