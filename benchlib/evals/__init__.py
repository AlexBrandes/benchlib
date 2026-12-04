"""benchlib.evals — quality and accuracy measurement.

``gate`` is the ``quality-gate`` workload class and its scorer registry;
``runner`` runs the public eval scorers (GSM8K, HumanEval, GPQA, context
window) and hosts the plugin scorers ``mmlu``, ``ifeval``, ``humanevalplus``,
``ruler`` and ``fidelity``. ``trial`` is the paired non-inferiority
``quality-trial`` class, with ``trial_planning`` and ``trial_scoring``.
"""
