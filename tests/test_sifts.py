from cath_af_manifest.sifts import SiftsSegment


def test_linear_segment_projects_with_constant_offset():
    segment = SiftsSegment(
        pdb_id="1a22", chain_id="A", uniprot_accession="P01241",
        res_range=(1, 191), sp_range=(27, 217),
    )
    assert segment.is_linear
    assert segment.offset == 26
    assert segment.project((10, 20)) == (36, 46)


def test_projection_clips_to_sifts_covered_span():
    segment = SiftsSegment(
        pdb_id="4bpx", chain_id="D", uniprot_accession="P49643",
        res_range=(35, 269), sp_range=(19, 253),
    )
    # domain spans 2-269, but SIFTS only covers 35-269: the result is
    # clipped to the overlap, not the full requested span.
    assert segment.project((2, 269)) == (19, 253)


def test_projection_returns_none_when_disjoint():
    segment = SiftsSegment(
        pdb_id="1x99", chain_id="A", uniprot_accession="Q8WZC9",
        res_range=(3, 145), sp_range=(1, 143),
    )
    assert segment.project((200, 210)) is None


def test_non_linear_segment_is_rejected():
    # A real SIFTS row (4wcj.A / C9RCK9) whose SEQRES span (243 residues)
    # and UniProt span (258 residues) disagree in length: a single offset
    # cannot be trusted to project any sub-range correctly.
    segment = SiftsSegment(
        pdb_id="4wcj", chain_id="A", uniprot_accession="C9RCK9",
        res_range=(22, 264), sp_range=(23, 280),
    )
    assert not segment.is_linear
    assert segment.project((30, 262)) is None
