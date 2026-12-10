# component: shared_plugins
# role: plugin_registry_package
# consumes: none
# produces: none
# db_role: none

"""HERA's plug-in registry and start-up checks (roadmap S2-02, S2-03, S2-03b;
S1-03a, S1-05 §5, V-6; CT-44 to CT-46, CT-48 to CT-51).

Modules: declaration (the eight point names, the entry-point name grammar, the
declaration a plug-in carries and the API-version form); registry (discovery
in the `hera.plugins` entry-point group and typed lookup); compatibility (a
point's spec, and the API-version, tier and capability checks); health (the
health result and the bounded start-up health check); checks (one point's
lookup, compatibility and health, recorded separately); classes (each
point's class at each tier); versions (the hera-core same-version check,
V-6); startup (fail-closed start: each point's outcome, the status lines,
the refusal and the start-up hook).

The registry finds and loads plug-ins, and the checks say whether one is
compatible and healthy; startup decides whether the host may start."""
