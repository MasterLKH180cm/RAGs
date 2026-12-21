# Knowledge dashboard

Open [the dashboard](http://127.0.0.1:8000/admin/) after following the [local-only setup](../docs/README_REFERENCE.md). It requires admin access and is off by default. Keep HTTPS in production. The app serves only the named public assets through the dashboard route.

- [index.html](index.html) defines the page.
- [style.css](style.css) controls presentation.
- [entry.json](entry.json) declares the order of the [JavaScript sources](js/). Each file must be valid JavaScript. They share one private function scope.
- Edit this directory directly. The Python wheel and Docker image include the same sources without an npm build. Run the service to preview the UI.
