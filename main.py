import os
import subprocess

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel

# --- CONFIGURATION ---
def _default_vivado_path():
    """Resolve Vivado executable for Windows or Linux."""
    env_path = os.getenv("VIVADO_PATH")
    if env_path and os.path.isfile(env_path):
        return env_path

    if os.name == "nt":
        candidates = [
            r"C:\Xilinx\Vivado\2022.2\bin\vivado.bat",
            r"C:\Program Files\Xilinx\Vivado\2022.2\bin\vivado.bat",
        ]
        for path in candidates:
            if os.path.isfile(path):
                return path

    linux_default = "/tools/Xilinx/Vivado/2022.2/bin/vivado"
    if os.path.isfile(linux_default):
        return linux_default

    return r"C:\Xilinx\Vivado\2022.2\bin\vivado.bat" if os.name == "nt" else linux_default


VIVADO_PATH = _default_vivado_path()
WORK_DIR = "working_dir"
PROJECT_NAME = "vergen_api"
APP_ROOT = os.path.dirname(os.path.abspath(__file__))

# --- AI SETUP ---
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY", ""),
    base_url="https://api.groq.com/openai/v1",
)
AI_MODEL = "llama-3.3-70b-versatile"

app = FastAPI()

app.mount("/static", StaticFiles(directory="frontend"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RequirementRequest(BaseModel):
    requirement: str


@app.get("/")
def read_root():
    return FileResponse("frontend/index.html")


def extract_utilization_stats(report_text):
    """Extract Slice LUTs and Registers from Vivado report text."""
    stats = {"luts": 0, "regs": 0}

    for line in report_text.split("\n"):
        if "Slice LUTs*" in line:
            for part in line.split("|"):
                clean_part = part.strip()
                if clean_part.replace(".", "", 1).isdigit():
                    try:
                        stats["luts"] = int(float(clean_part))
                        break
                    except ValueError:
                        pass
                elif clean_part.isdigit():
                    stats["luts"] = int(clean_part)
                    break

        if "Slice Registers" in line and "Register as Flip Flop" not in line:
            for part in line.split("|"):
                clean_part = part.strip()
                if clean_part.replace(".", "", 1).isdigit():
                    try:
                        stats["regs"] = int(float(clean_part))
                        break
                    except ValueError:
                        pass
                elif clean_part.isdigit():
                    stats["regs"] = int(clean_part)
                    break

    return stats


def parse_verilog_components(verilog_code):
    """Parse Verilog code for inputs, outputs, wires, registers, logic, and operators."""
    components = {
        "inputs": [],
        "outputs": [],
        "wires": [],
        "registers": [],
        "always_blocks": 0,
        "assigns": 0,
        "initial_blocks": 0,
        "operators_found": set(),
    }

    ops_to_find = [
        "+", "-", "*", "/", "%", "&&", "||", "!",
        "&", "|", "^", "~", "<", ">", "==", "!=",
    ]

    for line in verilog_code.split("\n"):
        stripped = line.strip()

        if "//" in stripped:
            stripped = stripped.split("//")[0].strip()

        is_input = ("input" in stripped) and ("output" not in stripped)
        is_output = "output" in stripped

        if is_input or is_output:
            clean_line = stripped.replace("input", "").replace("output", "")
            clean_line = clean_line.replace("wire", "").replace("reg", "")
            clean_line = clean_line.replace("[", " ").replace("]", " ")
            clean_line = clean_line.replace(";", "").replace(",", " ")
            clean_line = clean_line.replace("(", " ").replace(")", " ")

            for part in clean_line.split():
                if part.strip():
                    target_list = components["inputs"] if is_input else components["outputs"]
                    if part not in target_list:
                        target_list.append(part.strip())

        elif stripped.startswith("wire"):
            clean_line = stripped.replace("wire", "").replace("reg", "")
            clean_line = clean_line.replace("[", " ").replace("]", " ")
            clean_line = clean_line.replace(";", "").replace(",", " ")
            for part in clean_line.split():
                if part.strip() and part not in components["wires"]:
                    components["wires"].append(part.strip())

        elif stripped.startswith("reg"):
            clean_line = stripped.replace("reg", "").replace("wire", "")
            clean_line = clean_line.replace("[", " ").replace("]", " ")
            clean_line = clean_line.replace(";", "").replace(",", " ")
            clean_line = clean_line.replace("(", " ").replace(")", " ")
            for part in clean_line.split():
                if part.strip() and part not in components["registers"]:
                    components["registers"].append(part.strip())

        if "always" in stripped or "@" in stripped:
            components["always_blocks"] += 1

        if stripped.startswith("assign"):
            components["assigns"] += 1

        if stripped.startswith("initial"):
            components["initial_blocks"] += 1

        for op in ops_to_find:
            if op in stripped:
                components["operators_found"].add(op)

    return {
        "inputs": components["inputs"],
        "outputs": components["outputs"],
        "wires": components["wires"],
        "registers": components["registers"],
        "logic": {
            "always_blocks": components["always_blocks"],
            "assigns": components["assigns"],
            "initial_blocks": components["initial_blocks"],
        },
        "operators": sorted(list(components["operators_found"])),
    }


def analyze_logic_method(verilog_code):
    """Determine if logic is case-based, if-else, or dataflow."""
    has_case = "case (" in verilog_code or "case(" in verilog_code
    has_if = "if (" in verilog_code or "if(" in verilog_code
    has_assign = "assign " in verilog_code

    if has_case and has_if:
        return "Hybrid Logic (Case + If-Else)"
    if has_case:
        return "Case-Structured (Multiplexer Based)"
    if has_if:
        return "If-Else Structured (Priority Logic)"
    if has_assign:
        return "Combinatorial/Dataflow (Immediate Assignment)"
    return "Sequential Logic Only"


def analyze_operator_difference(comps_gen, comps_opt):
    """Compare operators between general and optimized code."""
    ops_gen = set(comps_gen["operators"])
    ops_opt = set(comps_opt["operators"])

    removed = list(ops_gen - ops_opt)
    added = list(ops_opt - ops_gen)

    if not removed and not added:
        return "No change in arithmetic/bitwise operators."

    parts = []
    if removed:
        parts.append(f"Removed: {', '.join(removed)}")
    if added:
        parts.append(f"Added: {', '.join(added)}")
    return ". ".join(parts)


def extract_critical_path(timing_text):
    """Extract WNS (Worst Negative Slack) from Vivado timing summary."""
    wns = 0.0

    for line in timing_text.split("\n"):
        if "WNS" in line:
            parts = line.split(":")
            if len(parts) > 1:
                val_str = parts[1].strip().split()[0]
                try:
                    wns = float(val_str)
                except ValueError:
                    pass
            break

    status = "PASS (Positive Slack)"
    if wns < 0:
        status = f"FAIL (Violation by {abs(wns)} ns)"

    return {"wns": wns, "status": status}


def generate_detailed_summary(stats_gen, comps_gen, stats_opt, comps_opt, diff_data):
    """Generate a written comparison report based on metrics."""
    summary_points = []

    if stats_opt["luts"] < stats_gen["luts"]:
        luts_saved = stats_gen["luts"] - stats_opt["luts"]
        summary_points.append(
            f"Hardware Area: Optimized design reduced Slice LUT usage by "
            f"{luts_saved} units ({diff_data['lut_saved_pct']}%), indicating a "
            f"smaller physical footprint."
        )
    elif stats_opt["luts"] > stats_gen["luts"]:
        summary_points.append(
            "Hardware Area: Optimized design increased resource usage slightly, "
            "likely trading area for improved timing performance."
        )
    else:
        summary_points.append(
            "Hardware Area: Resource utilization remained stable between versions."
        )

    wires_gen = len(comps_gen["wires"])
    wires_opt = len(comps_opt["wires"])

    if wires_opt < wires_gen:
        wires_removed = wires_gen - wires_opt
        summary_points.append(
            f"Signal Complexity: Internal signal routing simplified by eliminating "
            f"{wires_removed} redundant wires, promoting better resource sharing."
        )
    elif wires_opt > wires_gen:
        summary_points.append(
            "Signal Complexity: Added internal signals for logic clarity or retiming."
        )

    assigns_gen = comps_gen["logic"]["assigns"]
    assigns_opt = comps_opt["logic"]["assigns"]

    if assigns_opt < assigns_gen:
        summary_points.append(
            f"Logic Structure: Refactored {assigns_gen - assigns_opt} immediate "
            f"assignment statements into sequential blocks, potentially improving timing."
        )
    elif assigns_opt > assigns_gen:
        summary_points.append(
            "Logic Structure: Converted logic to immediate assignments to increase "
            "clock speed or flatten logic."
        )

    removed_ops = set(comps_gen["operators"]) - set(comps_opt["operators"])
    added_ops = set(comps_opt["operators"]) - set(comps_gen["operators"])

    if removed_ops:
        summary_points.append(
            f"Arithmetic/Logic: Eliminated complex operations such as "
            f"{', '.join(removed_ops)} to reduce synthesis complexity."
        )
    if added_ops:
        summary_points.append(
            f"Arithmetic/Logic: Introduced specific operations "
            f"{', '.join(added_ops)} to simplify logic flow."
        )

    body = " ".join(summary_points)
    if body:
        body += " "
    return (
        body
        + "Overall, the optimized design prioritizes synthesis efficiency and "
        "resource minimization suitable for FPGAs."
    )


def generate_verilog_suite(requirement):
    """Generate general, optimized, testbench, and component list blocks."""
    if not client.api_key:
        raise Exception("GROQ_API_KEY is not set. Add it to your environment or .env file.")

    prompt = f"""
    You are a Senior VLSI Engineer.
    Requirement: {requirement}

    Generate four blocks of text.

    Block 1: General Implementation (Readability focus).
    Constraints:
    1. Name module exactly 'top'.
    2. Use standard Verilog-2001 syntax.
    3. Focus on clear structure and readability.

    Separator: ---OPTIMIZED---

    Block 2: Optimized Implementation (Area/Power focus).
    Constraints:
    1. Name module exactly 'top'.
    2. Minimize Slice LUTs and Flip Flops.
    3. Use resource sharing, if applicable.
    4. Use efficient logic (e.g., Case statements over nested Ifs).
    5. For complex logic (like FSMs), use 'case' statements with a 'default' case to avoid inferred latches.

    Separator: ---TESTBENCH---

    Block 3: Testbench.
    Constraints:
    1. Name module exactly 'tb_top'.
    2. Instantiate 'top' module inside.
    3. Generate test vectors.

    Separator: ---COMPONENTS---

    Block 4: Component Analysis (JSON Format).
    Review Optimized Implementation (Block 2). Identify which components are present.
    Look specifically for: AND Gates, OR, NOT Gates, XOR Gates, NAND Gates, NOR Gates,
    Flip-Flops, Registers, Latches, Multiplexers (MUX), Demultiplexers (DEMUX), Buffers,
    Half Adder, Full Adder, Subtractors, Comparators, Multipliers, Counters, Decoders,
    Encoders, Priority Encoders, RAM, ROM, FIFO.

    Output MUST be a Python list of strings ONLY. Example: ["Counter", "XOR Gates", "Flip-Flops"]
    """

    try:
        completion = client.chat.completions.create(
            model=AI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        full_response = completion.choices[0].message.content

        code_general = ""
        code_optimized = ""
        code_testbench = ""
        components_list = []

        if "---OPTIMIZED---" in full_response:
            parts = full_response.split("---OPTIMIZED---")
            code_general = parts[0].strip()
            rest = parts[1]
        else:
            code_general = full_response
            rest = ""

        if "---TESTBENCH---" in rest:
            parts = rest.split("---TESTBENCH---")
            code_optimized = parts[0].strip()
            rest = parts[1]
        else:
            code_optimized = rest
            rest = ""

        if "---COMPONENTS---" in rest:
            parts = rest.split("---COMPONENTS---")
            code_testbench = parts[0].strip()
            raw_components = parts[1].strip()

            if "```" in raw_components:
                raw_components = raw_components.split("```")[1]
                raw_components = raw_components.replace("python", "").replace("json", "")

            try:
                components_list = eval(raw_components)
            except Exception:
                components_list = []
        else:
            code_testbench = rest
            components_list = []

        if "```" in code_general:
            code_general = code_general.split("```")[1].replace("verilog", "").replace("Verilog", "")
        if "```" in code_optimized:
            code_optimized = code_optimized.split("```")[1].replace("verilog", "").replace("Verilog", "")
        if "```" in code_testbench:
            code_testbench = code_testbench.split("```")[1].replace("verilog", "").replace("Verilog", "")

        return (
            code_general.strip(),
            code_optimized.strip(),
            code_testbench.strip(),
            components_list,
        )

    except Exception as e:
        raise Exception(f"AI Error: {e}") from e


def _vivado_has_errors(stdout, stderr):
    combined = f"{stdout}\n{stderr}".lower()
    if "synthesis failed" in combined or "error:" in combined:
        return True
    if "0 errors" in combined:
        return False
    return " error" in combined


def _tcl_path(path):
    """Absolute path with forward slashes for Vivado TCL on Windows."""
    return os.path.abspath(path).replace("\\", "/")


def run_synthesis(verilog_code, name_suffix="optimized"):
    """Run Vivado synthesis and return report, status, and stats."""
    work_dir = os.path.join(APP_ROOT, WORK_DIR)
    os.makedirs(work_dir, exist_ok=True)

    file_name = f"design_{name_suffix}.v"
    verilog_path = os.path.join(work_dir, file_name)
    with open(verilog_path, "w", encoding="utf-8") as f:
        f.write(verilog_code)

    checkpoint_name = f"checkpoint_{name_suffix}.dcp"
    timing_path = _tcl_path(os.path.join(work_dir, f"timing_{name_suffix}.txt"))
    report_path_tcl = _tcl_path(os.path.join(work_dir, f"report_{name_suffix}.txt"))
    checkpoint_path = _tcl_path(os.path.join(work_dir, checkpoint_name))
    verilog_tcl = _tcl_path(verilog_path)
    project_dir = _tcl_path(os.path.join(work_dir, f"tmp_project_{name_suffix}"))

    tcl_content = f"""
create_project -force {PROJECT_NAME}_{name_suffix} {project_dir} -part xc7a35tcpg236-1
add_files {{{verilog_tcl}}}
set_property top top [get_filesets sources_1]
synth_design -top top
report_timing_summary -file {timing_path} -quiet
report_utilization -file {report_path_tcl}
write_checkpoint -force {checkpoint_path}
exit
"""

    tcl_path = os.path.join(work_dir, f"run_{name_suffix}.tcl")
    with open(tcl_path, "w", encoding="utf-8") as f:
        f.write(tcl_content)

    if not os.path.isfile(VIVADO_PATH):
        return (
            f"Vivado not found at: {VIVADO_PATH}. Set VIVADO_PATH in .env if installed elsewhere.",
            "FAIL",
            {"luts": 0, "regs": 0},
        )

    try:
        result = subprocess.run(
            [VIVADO_PATH, "-mode", "batch", "-source", _tcl_path(tcl_path)],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=APP_ROOT,
        )

        report_path = os.path.join(work_dir, f"report_{name_suffix}.txt")

        if not os.path.exists(report_path):
            return "Report not generated.", "FAIL", {"luts": 0, "regs": 0}

        if _vivado_has_errors(result.stdout, result.stderr):
            synthesis_status = "FAIL (Syntax/Compile Error)"
        else:
            synthesis_status = "PASS"

        with open(report_path, "r", encoding="utf-8") as f:
            report_data = f.read()

        stats = extract_utilization_stats(report_data)
        return report_data, synthesis_status, stats

    except FileNotFoundError:
        return (
            f"Vivado not found at: {VIVADO_PATH}",
            "FAIL",
            {"luts": 0, "regs": 0},
        )
    except Exception as e:
        return f"System Error: {str(e)}", "FAIL", {"luts": 0, "regs": 0}


@app.post("/generate")
async def generate_code(req: RequirementRequest):
    try:
        general, optimized, testbench, components = generate_verilog_suite(req.requirement)

        report_gen, status_gen, stats_gen = run_synthesis(general, "general")
        report_opt, status_opt, stats_opt = run_synthesis(optimized, "optimized")

        comparison_summary = {
            "lut_diff": stats_gen["luts"] - stats_opt["luts"],
            "reg_diff": stats_gen["regs"] - stats_opt["regs"],
            "lut_saved_pct": 0,
        }

        if stats_gen["luts"] > 0:
            comparison_summary["lut_saved_pct"] = round(
                (comparison_summary["lut_diff"] / stats_gen["luts"]) * 100, 1
            )

        if comparison_summary["lut_diff"] > 0:
            text_summary = (
                f"Optimized code reduced LUT usage by {comparison_summary['lut_diff']} "
                f"({comparison_summary['lut_saved_pct']}%). Logic efficiency improved."
            )
        else:
            text_summary = (
                "Optimized code maintains hardware efficiency with similar resource usage."
            )

        comps_general = parse_verilog_components(general)
        comps_optimized = parse_verilog_components(optimized)

        detailed_summary_text = generate_detailed_summary(
            stats_gen, comps_general, stats_opt, comps_optimized, comparison_summary
        )

        logic_method = analyze_logic_method(optimized)
        op_diff = analyze_operator_difference(comps_general, comps_optimized)

        timing_report_path = os.path.join(APP_ROOT, WORK_DIR, "timing_optimized.txt")
        if os.path.exists(timing_report_path):
            with open(timing_report_path, "r", encoding="utf-8") as f:
                timing_data = f.read()
        else:
            timing_data = "Timing report not generated."

        timing_analysis = extract_critical_path(timing_data)

        return {
            "status": "success",
            "verilog_code_general": general,
            "verilog_code_optimized": optimized,
            "testbench_code": testbench,
            "report": report_opt,
            "report_general": report_gen,
            "synthesis_status": status_opt,
            "synthesis_status_general": status_gen,
            "stats_general": stats_gen,
            "stats_optimized": stats_opt,
            "comparison_summary": comparison_summary,
            "comparison_text": text_summary,
            "detailed_summary": detailed_summary_text,
            "logic_method": logic_method,
            "operator_difference": op_diff,
            "critical_path": timing_analysis,
            "components_general": comps_general,
            "components_optimized": comps_optimized,
            "high_level_components": components,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/download-schematic")
def download_schematic():
    file_path = os.path.join(APP_ROOT, WORK_DIR, "checkpoint_optimized.dcp")
    if os.path.exists(file_path):
        return FileResponse(
            file_path,
            filename="hardware_circuit.dcp",
            media_type="application/octet-stream",
        )
    raise HTTPException(status_code=404, detail="File not found. Please run synthesis first.")


@app.get("/download-timing")
def download_timing():
    file_path = os.path.join(APP_ROOT, WORK_DIR, "timing_optimized.txt")
    if os.path.exists(file_path):
        return FileResponse(
            file_path,
            filename="timing_summary.txt",
            media_type="application/octet-stream",
        )
    raise HTTPException(status_code=404, detail="Timing report not found.")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
