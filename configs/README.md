# Experiment configurations

Use these five top-level YAML files for the documented workflows:

- `figure1.yaml`: Figure 1 main experiment.
- `figure2.yaml`: Figure 2 canonical training configuration.
- `figure3_4.yaml`: shared configuration for Figures 3 and 4.
- `figure3_4_fedscgen.yaml`: method-specific parameters for the FedscGen baseline used in Figures 3 and 4.
- `figure5.yaml`: Figure 5 privacy attacks and privacy accounting.

The Figure 3/4 driver uses both the shared configuration and the FedscGen
configuration. Figure 5 requires the Figure 2 results and a separately prepared
SecretFlow-SPU environment for the secure-computation step.

The explicit-embedding comparison in Figure 5 uses
`legacy/figure2_freshqueue_baseline.yaml`. See the
[reproduction guide](../docs/reproduction.md) for the full commands.
