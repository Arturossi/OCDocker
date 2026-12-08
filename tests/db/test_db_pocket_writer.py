#!/usr/bin/env python3

# Description
###############################################################################
'''
Tests for the pipeline pocket writer that fills the Pockets table.

Usage:

pytest tests/db/test_db_pocket_writer.py
'''

# Imports
###############################################################################
import pytest

from pathlib import Path
from sqlalchemy import inspect
from sqlalchemy.orm import sessionmaker

import OCDocker.DB.DB as ocdb
import OCDocker.DB.Models.Base as ocbase

from OCDocker.CLI.workflow import _store_pocket_in_db
from OCDocker.DB.DBMinimal import create_engine
from OCDocker.DB.Models.Pockets import Pockets
from OCDocker.DB.Models.Receptors import Receptors

# License
###############################################################################
'''Copyright (c) Federal University of Rio de Janeiro (UFRJ), Artur Duque Rossi, and Pedro Henrique Monteiro Torres.

SPDX-License-Identifier: BSD-3-Clause

See the LICENSE file for full terms.
'''

# Classes
###############################################################################


class _ReceptorStub:
    '''Minimal stand-in exposing the two attributes the pocket writer reads.'''

    def __init__(self, name: str, path: str) -> None:
        self.name = name
        self.path = path


# Functions
###############################################################################
## Private ##

def _pdb_atom(serial: int, name: str, resname: str, chain: str, resnum: int, x: float, y: float, z: float, element: str) -> str:
    '''Format one PDB ATOM record.'''

    return (
        f"ATOM  {serial:5d} {name:<4s} {resname:>3s} {chain}{resnum:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2s}\n"
    )

def _write_receptor(path: Path) -> None:
    '''Write a receptor with LYS, ASP and SER near the origin and GLY 20 A away.'''

    residues = [
        ("LYS", "A", 1, [("N", 2.0, 0.0, 0.0, "N"), ("CA", 3.0, 0.0, 0.0, "C"), ("NZ", 1.5, 0.5, 0.0, "N")]),
        ("ASP", "A", 2, [("N", 0.0, 2.5, 0.0, "N"), ("CA", 0.0, 3.5, 0.0, "C"), ("OD1", 0.0, 2.0, 0.5, "O"), ("OD2", 0.0, 2.0, -0.5, "O")]),
        ("GLY", "A", 3, [("N", 20.0, 0.0, 0.0, "N"), ("CA", 21.0, 0.0, 0.0, "C")]),
        ("SER", "B", 1, [("N", 0.0, 0.0, 7.0, "N"), ("CA", 0.0, 0.0, 8.0, "C"), ("OG", 0.0, 0.0, 9.5, "O")]),
    ]
    lines = ["HEADER    TEST POCKET\n"]
    serial = 1
    for resname, chain, resnum, atoms in residues:
        for name, x, y, z, element in atoms:
            lines.append(_pdb_atom(serial, name, resname, chain, resnum, x, y, z, element))
            serial += 1
    path.write_text("".join(lines))

def _write_box(path: Path, center: tuple) -> None:
    '''Write a docking box file in the OCDocker format with the given centre.'''

    x, y, z = center
    path.write_text(
        "HEADER    CORNERS OF BOX\n"
        f"REMARK    CENTER (X Y Z)      {x:8.3f}{y:8.3f}{z:8.3f}\n"
        "REMARK    DIMENSIONS (X Y Z)    10.000  10.000  10.000\n"
    )

## Public ##

@pytest.fixture
def pocket_db(tmp_path, monkeypatch):
    '''
    Fixture binding the models to an in-memory database holding one receptor row.
    '''

    engine = create_engine("sqlite:///:memory:")  # type: ignore[arg-type]
    ocdb.create_tables(engine)
    monkeypatch.setattr(ocbase, "session", sessionmaker(bind=engine))

    receptor_file = tmp_path / "receptor.pdb"
    _write_receptor(receptor_file)

    box_file = tmp_path / "box0.pdb"
    _write_box(box_file, (0.0, 0.0, 0.0))

    assert Receptors.insert_or_update({"name": "test_receptor"})

    return {
        "engine": engine,
        "receptor": _ReceptorStub("test_receptor", str(receptor_file)),
        "receptor_id": Receptors.find_first("test_receptor").id,
        "box": box_file,
    }


@pytest.mark.order(418)
def test_create_tables_emits_the_pockets_table(pocket_db):
    '''The pockets table is created alongside the three it joins.'''

    tables = set(inspect(pocket_db["engine"]).get_table_names())
    assert {"complexes", "ligands", "pockets", "receptors"} <= tables


@pytest.mark.order(419)
def test_store_pocket_in_db_writes_definition_and_descriptors(pocket_db):
    '''The pocket row carries its receptor, its definition and every descriptor.'''

    stored, pocket_name = _store_pocket_in_db(pocket_db["receptor"], pocket_db["receptor_id"], str(pocket_db["box"]))
    assert stored
    assert pocket_name == "test_receptor_box0"

    with ocbase.session() as s:
        row = s.query(Pockets).filter(Pockets.name == pocket_name).one()
        assert row.receptor_id == pocket_db["receptor_id"]
        assert row.center == "0.000,0.000,0.000"
        assert row.radius == pytest.approx(12.0)
        assert row.residues == "A:1::LYS;A:2::ASP;B:1::SER"
        assert row.TotalAALength == 3
        assert row.countChain == 2
        assert row.countK == 1 and row.countD == 1 and row.countS == 1 and row.countG == 0
        for descriptor in Pockets.allDescriptors:
            assert getattr(row, descriptor) is not None


@pytest.mark.order(420)
def test_store_pocket_in_db_is_idempotent(pocket_db):
    '''Storing the same receptor and box twice updates the row instead of adding one.'''

    for _ in range(2):
        stored, _ = _store_pocket_in_db(pocket_db["receptor"], pocket_db["receptor_id"], str(pocket_db["box"]))
        assert stored

    with ocbase.session() as s:
        assert s.query(Pockets).count() == 1


@pytest.mark.order(421)
def test_store_pocket_in_db_rejects_a_centre_with_no_residues(pocket_db):
    '''A centre far from every residue stores nothing.'''

    far_box = pocket_db["box"].parent / "box_far.pdb"
    _write_box(far_box, (100.0, 100.0, 100.0))

    stored, _ = _store_pocket_in_db(pocket_db["receptor"], pocket_db["receptor_id"], str(far_box))
    assert not stored

    with ocbase.session() as s:
        assert s.query(Pockets).count() == 0
