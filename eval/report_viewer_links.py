"""Make default sample-viewer links follow the host serving the report."""

VIEWER_LINKS = r"""
<script>
document.addEventListener("DOMContentLoaded", () => {
  const {protocol, hostname} = window.location;
  if (!["http:", "https:"].includes(protocol)) return;
  const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(hostname);
  for (const link of document.querySelectorAll('a[href^="http://127.0.0.1:8013/"]')) {
    const target = new URL(link.href);
    target.hostname = hostname;
    if (!loopback) target.port = "8111";
    link.href = target.href;
  }
}, {once: true});
</script>
"""
