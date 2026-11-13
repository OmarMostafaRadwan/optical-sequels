# R1 literature verification (for §3.10 / §3.8 of REVISION_PLAN_R1)

Verified 2026-11-12 from Crossref, arXiv abs pages, NeurIPS proceedings,
OpenAlex and the Mendeley page. Fields not confirmed are marked UNVERIFIED.

## Decisions this implies

- **"First" claims (R3.6).** No conformal or calibrated-UQ work on optical
  soft-failure *time-to-failure* prediction or its actuation layer was found.
  But conformal prediction *with decision policies* already exists for optical
  QoT feasibility (Rezaei et al. OFC 2026), as does *conformal risk control/LTT*
  (Rezaei et al. JLT 2026, early access). So scope every "first" claim to
  soft-failure TTF prediction and its actuation, use "to our knowledge" once,
  and cite and contrast both papers in §II-C.
- **Dataset creators (R1.3d, R3.4).**
  - Mendeley page: "Network has 756 lightpaths." It gives values "for each
    lightpath and each label". Train/test files have 900/300 samples "for each
    lightpath and each label". The page states no splitting protocol.
  - Creators' paper: Ghosh & Adhya, Computer Networks 262, 111159 (2025). Its
    abstract does not describe the split, and the full text was not accessible.
  - **The submitted §IV-B says the creators' test set "is the temporal
    continuation of the same lightpaths" — this is NOT verified by any source
    we could read. Remove it or rephrase it as what the Mendeley page states.**
- **R3.7 suggested reference.**
  - Paper: Ruparel, J. Cloud Computing 15, 84 (2026), and CloudCom 2025.
  - Fit: it applies Wasserstein/moment DRO to operational scheduling and
    battery dispatch in cloud data-centre infrastructure, evaluated on
    out-of-distribution scenarios.
  - Verdict: it fits "DRO applied to operational decisions in computing
    infrastructure" (not optical/communication networks), so it may be cited
    as an application example next to the standard Wasserstein-DRO reference.
    The journal version is enough; the conference version is the same
    single-author work.
- **Predecessor entry [1].** Crossref gives Sci. Rep. **16**(1), art.
  **16139** (2026), and the author ORDER is: Ola Mohammed Ali, **Ali** Mostafa
  A. Radwan, **Omar** Mostafa A. Radwan, M. M. Elsherbini. `refs.bib` lists
  O. M. A. Radwan before A. M. A. Radwan. **Author decision needed** (the
  family supplied the order; the published record differs). Not changed.

## BibTeX (verified fields only)

```bibtex
@inproceedings{rezaei2026policy,
  author    = {Rezaei, Kiarash and Ayoub, Omran and Monti, Paolo and Natalino, Carlos},
  title     = {Policy-driven Conformal Prediction for Trustworthy {QoT} Estimation},
  booktitle = {Proc.\ Optical Fiber Communication Conference (OFC)},
  pages     = {M4A.3},
  year      = {2026},
  doi       = {10.1364/OFC.2026.M4A.3}
}
@article{rezaei2026crc,
  author  = {Rezaei, Kiarash and Ayoub, Omran and Monti, Paolo and Natalino, Carlos},
  title   = {Conformal Risk Control for {QoT}-Aware Lightpath Feasibility Under Technology-Driven Domain Shift},
  journal = {Journal of Lightwave Technology},
  year    = {2026},
  note    = {early access},
  doi     = {10.1109/JLT.2026.3752946}
}
@article{ghosh2025cascaded,
  author  = {Ghosh, Subhendu and Adhya, Aneek},
  title   = {Soft failure detection and identification in optical networks using cascaded deep learning model},
  journal = {Computer Networks},
  volume  = {262}, pages = {111159}, year = {2025},
  doi     = {10.1016/j.comnet.2025.111159}
}
@inproceedings{tibshirani2019covshift,
  author    = {Tibshirani, Ryan J. and Foygel Barber, Rina and Cand{\`e}s, Emmanuel J. and Ramdas, Aaditya},
  title     = {Conformal Prediction Under Covariate Shift},
  booktitle = {Advances in Neural Information Processing Systems 32},
  pages     = {2530--2540}, year = {2019}
}
@article{cauchois2024robust,
  author  = {Cauchois, Maxime and Gupta, Suyash and Ali, Alnur and Duchi, John C.},
  title   = {Robust Validation: Confident Predictions Even When Distributions Shift},
  journal = {Journal of the American Statistical Association},
  volume  = {119}, number = {548}, pages = {3033--3044}, year = {2024},
  doi     = {10.1080/01621459.2023.2298037}
}
@inproceedings{gibbs2021aci,
  author    = {Gibbs, Isaac and Cand{\`e}s, Emmanuel},
  title     = {Adaptive Conformal Inference Under Distribution Shift},
  booktitle = {Advances in Neural Information Processing Systems 34},
  pages     = {1660--1672}, year = {2021}
}
@article{mohajerin2018wasserstein,
  author  = {Mohajerin Esfahani, Peyman and Kuhn, Daniel},
  title   = {Data-driven distributionally robust optimization using the {Wasserstein} metric: performance guarantees and tractable reformulations},
  journal = {Mathematical Programming},
  volume  = {171}, number = {1--2}, pages = {115--166}, year = {2018},
  doi     = {10.1007/s10107-017-1172-1}
}
@article{nadeau2003inference,
  author  = {Nadeau, Claude and Bengio, Yoshua},
  title   = {Inference for the Generalization Error},
  journal = {Machine Learning},
  volume  = {52}, number = {3}, pages = {239--281}, year = {2003},
  doi     = {10.1023/A:1024068626366}
}
@article{ruparel2026carbon,
  author  = {Ruparel, Hardik},
  title   = {Carbon-aware scheduling and distributionally robust optimization for cloud systems: forecasting, battery storage, and adaptive ambiguity refinement},
  journal = {Journal of Cloud Computing},
  volume  = {15}, number = {1}, pages = {84}, year = {2026},
  doi     = {10.1186/s13677-026-00904-7}
}
```

Other relevant optical-ML items found (optional citations):
- Natalino, Monteiro, Monti, OFC 2026 M3A.2, doi 10.1364/OFC.2026.M3A.2.
  Uses the Ghosh–Adhya dataset (Siamese anomaly detection, no UQ).
- Di Cicco et al., BalkanCom 2022, doi 10.1109/BalkanCom55633.2022.9900791.
  Calibrated probabilistic QoT regression.
- Akbari et al., JOCN 17(6) 514 (2025), doi 10.1364/JOCN.558452.
  The SDM QoT datasets.

Audit URLs: api.crossref.org/works/<doi> for every DOI entry; arxiv.org/abs/
2606.12501, 2611.13893, 2606.10827; proceedings.neurips.cc for the two NeurIPS
entries; api.openalex.org for the abstracts; data.mendeley.com/datasets/
y3pspy7j83/1.
