// app.js

document.addEventListener("DOMContentLoaded", async () => {
    const appLoader = document.getElementById("app-loader");
    setTimeout(() => {
        if (appLoader) appLoader.classList.add("hidden-loader");
    }, 1500);

    const logoReload = document.querySelector(".logo-reload");
    if (logoReload) {
        logoReload.addEventListener("click", () => window.location.reload());
    }

    // Manejo de la barra lateral
    const menuToggle = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar");
    
    menuToggle.addEventListener("click", () => {
        sidebar.classList.toggle("open");
    });
    
    // Navegación
    const navLinks = document.querySelectorAll(".nav-link");
    const views = document.querySelectorAll(".view");
    
    navLinks.forEach(link => {
        link.addEventListener("click", (e) => {
            const targetId = link.getAttribute("data-target");
            
            // Actualizar active classes
            navLinks.forEach(l => l.classList.remove("active"));
            link.classList.add("active");
            
            // Mostrar vista
            views.forEach(v => v.classList.add("hidden"));
            showElement(targetId);
            
            // Ocultar sidebar en movil
            if (window.innerWidth <= 768) {
                sidebar.classList.remove("open");
            }
            
            // Renderizar contenido bajo demanda
            if (targetId === "view-classics") renderClassics();
            if (targetId === "view-sam") renderSAM();
            if (targetId === "view-sam-v2") {
                if(typeof renderSamV2 === 'function') renderSamV2();
            }
            if (targetId === "view-vision") renderVisionPipeline();
            if (targetId === "view-clustering") loadClusteringView();
        });
    });
    
    // Estado inicial de la API
    updateHealthStatus();
    setInterval(updateHealthStatus, 30000); // Check cada 30s
    
    // Cargar la vista inicial (Clásicos)
    renderClassics();
});

async function updateHealthStatus() {
    const statusDot = document.querySelector("#api-status .dot");
    const statusText = document.getElementById("api-status");
    const modelInfo = document.getElementById("model-loaded-status");
    
    const health = await checkHealth();
    
    if (health) {
        statusDot.className = "dot online";
        statusText.innerHTML = '<span class="dot online"></span> API: Online';
        
        let sam_v1_status = health.sam_v1?.loaded ? "Listo" : "No cargado";
        let sam_v2_status = health.sam_v2?.loaded ? "Listo" : "No cargado";
        
        modelInfo.textContent = `S.A.M. v1: ${sam_v1_status} | S.A.M. v2: ${sam_v2_status}`;
    } else {
        statusDot.className = "dot offline";
        statusText.innerHTML = '<span class="dot offline"></span> API: Offline';
        modelInfo.textContent = "S.A.M.: Desconocido";
    }
}
