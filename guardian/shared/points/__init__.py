# component: shared_points
# role: plugin_points_package
# consumes: none
# produces: none
# db_role: none

"""HERA's plug-in points: each point's core contract (Protocol, PointSpec,
core refusal types) and its core default (roadmap S2-04 to S2-10; S1-03a,
S1-03b).

Modules: step_gate (the step-gate contract, S2-04) and step_gate_default
(its log-only core default, Community only). This package is core: it must
never import a gateway or fleet module (S2-01), and S2-21 includes it in
hera-core's module list, as it does guardian/shared/plugins/ (PK-7)."""
