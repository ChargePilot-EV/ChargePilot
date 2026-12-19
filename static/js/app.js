// ChargePilot frontend helpers: sample scenario pre-fill & dashboard Chart.js rendering

function fillDemoScenario(scenarioKey) {
  const scenarios = {
    scenarioA: {
      driver_name: "Karthik Nair",
      email: "karthik.nair@evdriver.in",
      charger_id: "CHG-BLR-101",
      session_id: "SES-9001",
      payment_tx_id: "TXN-5001",
      issue_description:
        "Paid Rs 500 via UPI at Indiranagar Fast Hub, but the charger showed EVCommunicationError fault and delivered 0 kWh. I am stranded with low battery."
    },
    scenarioB: {
      driver_name: "Meera Iyer",
      email: "meera.iyer@evdriver.in",
      charger_id: "CHG-UNKNOWN-999",
      session_id: "SES-UNKNOWN-000",
      payment_tx_id: "TXN-UNKNOWN-000",
      issue_description:
        "My charging attempt failed at an unverified partner station and I am unsure whether my payment was deducted."
    },
    slowCharging: {
      driver_name: "Vikram Desai",
      email: "vikram.desai@evdriver.in",
      charger_id: "CHG-MUM-309",
      session_id: "SES-9003",
      payment_tx_id: "TXN-5003",
      issue_description:
        "Connected to a 60 kW DC fast charger at BKC Plaza, but charging speed dropped to 10 kW and stayed very slow."
    }
  };

  const data = scenarios[scenarioKey];
  if (!data) return;

  for (const [field, value] of Object.entries(data)) {
    const el = document.getElementById(field);
    if (el) el.value = value;
  }
}

document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("[data-demo-scenario]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      document.querySelectorAll('[data-demo-scenario]').forEach(item => item.setAttribute('aria-pressed', String(item === btn)));
      fillDemoScenario(btn.getAttribute("data-demo-scenario"));
      document.getElementById('driver_name').focus();
    });
  });
});

function initDashboardCharts(priorityData, categoryData) {
  const priorityCanvas = document.getElementById("priorityChart");
  if (priorityCanvas && typeof Chart !== "undefined") {
    new Chart(priorityCanvas, {
      type: "doughnut",
      data: {
        labels: Object.keys(priorityData),
        datasets: [
          {
            data: Object.values(priorityData),
            backgroundColor: ["#ef4444", "#f59e0b", "#087665", "#64748b"],
            borderColor: "#ffffff",
            borderWidth: 2
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: "#284741", boxWidth: 12, padding: 14 }
          }
        }
      }
    });
  }

  const categoryCanvas = document.getElementById("categoryChart");
  if (categoryCanvas && typeof Chart !== "undefined") {
    new Chart(categoryCanvas, {
      type: "bar",
      data: {
        labels: Object.keys(categoryData),
        datasets: [
          {
            label: "Tickets",
            data: Object.values(categoryData),
            backgroundColor: "#087665",
            borderRadius: 4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            ticks: { color: "#536e68", font: { size: 11 } },
            grid: { display: false }
          },
          y: {
            beginAtZero: true,
            ticks: { color: "#536e68", stepSize: 1 },
            grid: { color: "#e2ece7" }
          }
        },
        plugins: {
          legend: { display: false }
        }
      }
    });
  }
}

function initAcnCharts(energyDist, dailyActivity, hourlyActivity, durationAnalysis) {
  if (typeof Chart === "undefined") return;

  const energyCanvas = document.getElementById("acnEnergyChart");
  if (energyCanvas && energyDist) {
    const energyOrder = ["0-5 kWh", "5-15 kWh", "15-30 kWh", "30+ kWh"];
    new Chart(energyCanvas, {
      type: "bar",
      data: {
        labels: energyOrder,
        datasets: [
          {
            label: "Sessions",
            data: energyOrder.map((k) => energyDist[k] || 0),
            backgroundColor: "#85b837",
            borderRadius: 4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: "#536e68" }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { color: "#536e68" }, grid: { color: "#e2ece7" } }
        },
        plugins: { legend: { display: false } }
      }
    });
  }

  const activityCanvas = document.getElementById("acnActivityChart");
  if (activityCanvas && Array.isArray(dailyActivity)) {
    new Chart(activityCanvas, {
      type: "line",
      data: {
        labels: dailyActivity.map((d) => d.date),
        datasets: [
          {
            label: "Total Energy (kWh)",
            data: dailyActivity.map((d) => d.total_kwh),
            borderColor: "#087665",
            backgroundColor: "rgba(8, 118, 101, 0.15)",
            fill: true,
            tension: 0.25,
            pointRadius: dailyActivity.length > 60 ? 0 : 2
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: "#536e68", font: { size: 11 }, maxTicksLimit: 12 }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { color: "#536e68" }, grid: { color: "#e2ece7" } }
        },
        plugins: {
          legend: { labels: { color: "#284741" } }
        }
      }
    });
  }

  const peakCanvas = document.getElementById("acnPeakHourChart");
  if (peakCanvas && Array.isArray(hourlyActivity)) {
    new Chart(peakCanvas, {
      type: "bar",
      data: {
        labels: hourlyActivity.map((h) => h.label),
        datasets: [
          {
            label: "Sessions (Local Hour)",
            data: hourlyActivity.map((h) => h.sessions),
            backgroundColor: "#087665",
            borderRadius: 3
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: "#536e68", font: { size: 10 }, maxTicksLimit: 12 }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { color: "#536e68" }, grid: { color: "#e2ece7" } }
        },
        plugins: {
          legend: { labels: { color: "#284741" } }
        }
      }
    });
  }

  const durCanvas = document.getElementById("acnDurationChart");
  if (durCanvas && durationAnalysis && durationAnalysis.connection_distribution) {
    const labels = Object.keys(durationAnalysis.connection_distribution);
    new Chart(durCanvas, {
      type: "bar",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Connection Duration",
            data: labels.map((k) => durationAnalysis.connection_distribution[k] || 0),
            backgroundColor: "#087665",
            borderRadius: 3
          },
          {
            label: "Active Charging Duration",
            data: labels.map((k) => (durationAnalysis.active_distribution || {})[k] || 0),
            backgroundColor: "#85b837",
            borderRadius: 3
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: "#536e68" }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { color: "#536e68" }, grid: { color: "#e2ece7" } }
        },
        plugins: {
          legend: { labels: { color: "#284741" } }
        }
      }
    });
  }
}

function initPhase2Charts(idleDist, hourlyIdle) {
  if (typeof Chart === "undefined") return;

  const idleCanvas = document.getElementById("acnIdleDistChart");
  if (idleCanvas && idleDist) {
    const idleOrder = ["0-30 min", "30-60 min", "60-120 min", "120-240 min", "240+ min"];
    new Chart(idleCanvas, {
      type: "bar",
      data: {
        labels: idleOrder,
        datasets: [
          {
            label: "Sessions",
            data: idleOrder.map((k) => idleDist[k] || 0),
            backgroundColor: ["#10b981", "#85b837", "#087665", "#f59e0b", "#ef4444"],
            borderRadius: 4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: "#536e68" }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { color: "#536e68" }, grid: { color: "#e2ece7" } }
        },
        plugins: { legend: { display: false } }
      }
    });
  }

  const hourlyIdleCanvas = document.getElementById("acnHourlyIdleChart");
  if (hourlyIdleCanvas && Array.isArray(hourlyIdle)) {
    new Chart(hourlyIdleCanvas, {
      type: "line",
      data: {
        labels: hourlyIdle.map((h) => h.label),
        datasets: [
          {
            label: "Avg Idle Time (min)",
            data: hourlyIdle.map((h) => h.avg_idle_min),
            borderColor: "#f59e0b",
            backgroundColor: "rgba(245, 158, 11, 0.14)",
            fill: true,
            tension: 0.25
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: "#536e68", font: { size: 10 }, maxTicksLimit: 12 }, grid: { display: false } },
          y: { beginAtZero: true, ticks: { color: "#536e68" }, grid: { color: "#e2ece7" } }
        },
        plugins: { legend: { labels: { color: "#284741" } } }
      }
    });
  }
}
