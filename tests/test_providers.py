import unittest

from providers import PROVIDER_IDS, provider_catalog


class ProviderCatalogTest(unittest.TestCase):
    def test_catalog_covers_every_registered_provider(self) -> None:
        catalog = provider_catalog()
        self.assertEqual({item["id"] for item in catalog}, set(PROVIDER_IDS))

    def test_catalog_exposes_model_and_configured_flag(self) -> None:
        for item in provider_catalog():
            self.assertTrue(item["label"])
            self.assertTrue(item["model"])
            self.assertIsInstance(item["configured"], bool)


if __name__ == "__main__":
    unittest.main()
