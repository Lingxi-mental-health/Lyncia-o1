"""Vendored course-patient engines (patient side only; never policy-visible).

``v2_tuned`` is a byte-identical copy of the workspace ``user/patient_env/v2_tuned``
(counsel-o1-framework), the patient the ``Cds_T3__P9b_v2-tuned`` conversations and their
``rl_build`` states were generated with. Copying keeps this repository's interpreter free
of workspace imports; the hashes below pin the copy (tests/test_patient_v2_tuned.py) and
equal the ``copy_sha256`` values in the workspace ``user/patient_env/SOURCES.json``.
Change the engine there first, then copy it here and update both tables.

Training reaches the engine only through ``harness_rl.env.patient_v2_tuned``.
"""

V2_TUNED_SHA256 = {
    "__init__.py": "0c6048b4a3057873881ab6e1418f0c2bdb0789622d74c9ce10b8899d87775832",
    "env.py": "da38a2f7157f99273afa541b4d3802a614fa373b3b23d4afdb921e75cfb14ac9",
    "dynamics.py": "d66edf6e6194e588180f9b83dee89a22bcd53d97fb3eb228be143341e2ac4656",
    "models.py": "b486657b5c39d9014e3edcd43ce940710f022a907b94f915cda7ae015b6d1292",
    "profile_init.py": "94fca0c4ccb32f4ff9e53a18fc4defd078c7b5344b370084dd775ecb7f45f82b",
    "tiers_v2.py": "edafb03fda39cfad104d2200ab1dc00962f6886b1c3fe46f53959e17df62a536",
    "validation.py": "8dc24addcab7a8ba19dab509d1e5ae2a2bcaf9fa80b95938471ff3fbb2644e05",
    "course/__init__.py": "21f186ed555dcd15ccfe2774fc7e993a3d2afa28138270b781329eb24ad163a3",
    "course/course.py": "9ad8cd5e0d853230435064f87a7e116a3d2f9bc92820c4f8f117782de9f69a58",
    "course/bridge.py": "9292bb8fefad13beae985fff57f63265edbc55840fb573e67857faa0951f5c20",
}
