"""Dependency acceptance checks using an isolated, synthetic Muninn corpus.

Run: python -m unittest discover -s tests -p test_dependency_updates.py -v
The real PDF corpus and Qdrant database are never opened. Scratch fixtures are
retained under the configured temporary directory for diagnostic inspection.
The first embedding run downloads the public BAAI/bge-small-en-v1.5 model.
"""

import asyncio
import hashlib
import importlib.metadata
import importlib.util
import io
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from packaging.version import Version


class DependencySecurityTests(unittest.TestCase):
    def test_installed_security_floors(self):
        floors = {
            "certifi": "2026.10.19",
            "filelock": "4.2.1",
            "h2": "4.4.1",
            "mcp": "1.30.0",
            "pillow": "13.0.0",
        }
        for name, floor in floors.items():
            with self.subTest(package=name):
                self.assertGreaterEqual(
                    Version(importlib.metadata.version(name)), Version(floor)
                )
        self.assertLess(Version(importlib.metadata.version("mcp")), Version("2"))
        self.assertLess(Version(importlib.metadata.version("pymupdf")), Version("2"))


class DependencyRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import a byte-identical source copy so ROOT and DB_DIR cannot reference
        # the checkout's research data, even if QDRANT_URL was set by the caller.
        cls.sandbox = Path(tempfile.mkdtemp(prefix="muninn-dependency-smoke-"))
        cls.source = cls.sandbox / "muninn_mcp.py"
        shutil.copyfile(Path(__file__).resolve().parents[1] / "muninn_mcp.py", cls.source)
        cls.env_patch = patch.dict(os.environ, {
            "QDRANT_URL": "",
            "PDF_DIR": str(cls.sandbox / "pdfs"),
            "FASTEMBED_CACHE_PATH": os.environ.get(
                "FASTEMBED_CACHE_PATH",
                str(Path(tempfile.gettempdir()) / "muninn-smoke-models"),
            ),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        })
        cls.env_patch.start()
        cls.addClassCleanup(cls.env_patch.stop)
        spec = importlib.util.spec_from_file_location("muninn_dependency_smoke", cls.source)
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot load the isolated Muninn source copy")
        cls.app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.app)
        cls.db = cls.app.client()
        cls.addClassCleanup(cls.db.close)
        cls.text = "Vector similarity search retrieves documents using semantic embeddings."
        vec = list(cls.app.embedder().embed([cls.text]))[0].tolist()
        cls.db.create_collection(
            cls.app.COLLECTION,
            vectors_config=cls.app.models.VectorParams(
                size=len(vec), distance=cls.app.models.Distance.COSINE
            ),
        )
        cls.pdf_name = "synthetic-vector-search.pdf"
        cls.doc_id = hashlib.sha1(cls.pdf_name.encode()).hexdigest()[:12]
        payload = {
            "doc_id": cls.doc_id,
            "title": "Synthetic vector-search fixture",
            "source_file": cls.pdf_name,
            "type": "raw",
            "page": 1,
            "total_pages": 1,
            "text": cls.text,
            "apa_inline": "(Synthetic Fixture, 2026)",
        }
        cls.db.upsert(cls.app.COLLECTION, points=[
            cls.app.models.PointStruct(id=1, vector=vec, payload=payload),
            cls.app.models.PointStruct(id=2, vector=vec, payload={
                **payload, "type": "page",
            }),
            cls.app.models.PointStruct(id=3, vector=vec, payload={
                **payload, "type": "meta", "page": None,
                "apa_reference": "Synthetic Fixture. (2026). Synthetic test document.",
                "apa_narrative": "Synthetic Fixture (2026)",
                "year": 2026,
            }),
        ])
        import fitz
        cls.app.PDF_DIR.mkdir()
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), cls.text)
        doc.save(cls.app.PDF_DIR / cls.pdf_name)
        doc.close()

    def test_database_is_isolated(self):
        self.assertIsNotNone(self.app.__file__)
        self.assertEqual(Path(self.app.__file__ or "").parent, self.sandbox)
        self.assertTrue((self.sandbox / "qdrant_db").is_dir())
        self.assertGreaterEqual(self.db.count(self.app.COLLECTION).count, 3)

    def test_embedding_and_vector_search(self):
        hits = self.app.search("semantic vector document retrieval", top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["doc_id"], self.doc_id)
        self.assertEqual(hits[0]["text"], self.text)
        self.assertEqual(hits[0]["retrieved_via"], "direct")
        self.assertEqual(hits[0]["apa_citation"], "(Synthetic Fixture, 2026, p. 1)")

    def test_document_listing_and_page_retrieval(self):
        docs = self.app.list_documents()
        self.assertEqual([d["doc_id"] for d in docs], [self.doc_id])
        self.assertEqual(self.app.get_page(self.doc_id, 1)["text"], self.text)
        self.assertIn("error", self.app.get_page(self.doc_id, 999))

    def test_citation_metadata(self):
        cite = self.app.get_citation(self.doc_id)
        self.assertFalse(cite["unresolved"])
        self.assertEqual(cite["apa_in_text"], "(Synthetic Fixture, 2026)")
        self.assertIn("error", self.app.get_citation("missing-document"))

    def test_pdf_render_and_highlight(self):
        from PIL import Image
        image, info = self.app.render_page(self.doc_id, 1, highlight="Vector similarity search")
        self.assertGreater(info["n_rects"], 0)
        self.assertEqual(info["highlight_method"], "exact")
        self.assertTrue(image.data.startswith(b"\x89PNG\r\n\x1a\n"))
        with Image.open(io.BytesIO(image.data)) as decoded:
            self.assertGreater(decoded.width, 0)
            self.assertGreater(decoded.height, 0)
        self.assertIn("error", self.app.render_page(self.doc_id, 999))
        self.assertIn("error", self.app.render_page("missing-document", 1))

    def test_mcp_tool_registration_and_call(self):
        async def check():
            tools = await self.app.mcp.list_tools()
            self.assertEqual({tool.name for tool in tools}, {
                "search", "save_hyde", "list_documents", "get_page",
                "get_citation", "render_page",
            })
            content = await self.app.mcp.call_tool("get_page", {"doc_id": self.doc_id, "page": 1})
            self.assertIn(self.text, str(content))
        asyncio.run(check())

    def test_hyde_save_is_idempotent_and_not_a_source(self):
        args = {"query": "fixture-only hypothesis", "hypothesis": self.text, "doc_id": self.doc_id}
        first = self.app.save_hyde(**args)
        second = self.app.save_hyde(**args)
        self.assertEqual(first["saved_id"], second["saved_id"])
        self.assertEqual(first["type"], "hyde")
        hits = self.app.search(self.text, note_type="hyde", top_k=1)
        self.assertEqual(hits[0]["type"], "hyde")
        self.assertIn("NOT a source", hits[0]["citation"])
        self.assertIsNone(hits[0]["apa_citation"])
        self.assertEqual(self.db.count(self.app.COLLECTION).count, 4)


if __name__ == "__main__":
    unittest.main()
