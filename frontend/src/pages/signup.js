import { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/router";
import { Loader2, ShieldCheck } from "lucide-react";
import { register } from "@/services/api";

export default function SignupPage() {
  const router = useRouter();
  const [values, setValues] = useState({ fullName: "", email: "", password: "", confirmPassword: "" });
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const update = (field) => (event) => {
    setValues((current) => ({ ...current, [field]: event.target.value }));
    setError("");
  };

  const submit = async (event) => {
    event.preventDefault();
    if (!values.email.trim()) return setError("Email is required.");
    if (values.password.length < 8) return setError("Password must be at least 8 characters.");
    if (values.password !== values.confirmPassword) return setError("Passwords do not match.");

    setSubmitting(true);
    setError("");
    try {
      await register(values);
      router.push("/login?registered=1");
    } catch (err) {
      setError(err.message || "Could not create your account. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="relative flex min-h-screen items-center justify-center overflow-hidden bg-[#0B0E14] px-4 py-10">
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top,_rgba(99,102,241,0.10),_transparent_60%)]" aria-hidden="true" />
      <div className="relative w-full max-w-sm">
        <div className="mb-8 flex flex-col items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-indigo-500/10 ring-1 ring-indigo-400/20">
            <span className="font-display text-base font-bold text-indigo-300">Z</span>
          </div>
          <p className="font-display text-base font-semibold text-slate-100">ZentraX <span className="text-slate-500">AI</span></p>
        </div>
        <div className="rounded-2xl border border-white/10 bg-white/[0.02] p-6 shadow-2xl shadow-black/40 sm:p-7">
          <h1 className="text-lg font-semibold text-slate-100">Create your account</h1>
          <p className="mt-1 text-sm text-slate-500">Set up your ZentraX workspace.</p>
          {error && <div role="alert" className="mt-4 rounded-lg border border-red-400/20 bg-red-500/10 px-3 py-2 text-sm text-red-300">{error}</div>}
          <form onSubmit={submit} className="mt-6 space-y-4">
            <div>
              <label htmlFor="fullName" className="mb-1.5 block text-xs font-medium text-slate-400">Full name</label>
              <input id="fullName" autoComplete="name" value={values.fullName} onChange={update("fullName")} className="w-full rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2.5 text-sm text-slate-100 outline-none focus:border-indigo-400/40 focus:ring-2 focus:ring-indigo-400/30" placeholder="Your name" />
            </div>
            <div>
              <label htmlFor="email" className="mb-1.5 block text-xs font-medium text-slate-400">Email</label>
              <input id="email" type="email" required autoComplete="email" value={values.email} onChange={update("email")} className="w-full rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2.5 text-sm text-slate-100 outline-none focus:border-indigo-400/40 focus:ring-2 focus:ring-indigo-400/30" placeholder="you@company.com" />
            </div>
            <div>
              <label htmlFor="password" className="mb-1.5 block text-xs font-medium text-slate-400">Password</label>
              <input id="password" type="password" required minLength={8} autoComplete="new-password" value={values.password} onChange={update("password")} className="w-full rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2.5 text-sm text-slate-100 outline-none focus:border-indigo-400/40 focus:ring-2 focus:ring-indigo-400/30" placeholder="At least 8 characters" />
            </div>
            <div>
              <label htmlFor="confirmPassword" className="mb-1.5 block text-xs font-medium text-slate-400">Confirm password</label>
              <input id="confirmPassword" type="password" required autoComplete="new-password" value={values.confirmPassword} onChange={update("confirmPassword")} className="w-full rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2.5 text-sm text-slate-100 outline-none focus:border-indigo-400/40 focus:ring-2 focus:ring-indigo-400/30" placeholder="Repeat your password" />
            </div>
            <button type="submit" disabled={submitting} className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-500 px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-60">
              {submitting && <Loader2 className="h-4 w-4 animate-spin" />}{submitting ? "Creating account…" : "Create account"}
            </button>
          </form>
          <div className="mt-4 flex items-center justify-center gap-1.5 text-[11px] text-slate-600"><ShieldCheck className="h-3.5 w-3.5 text-teal-400/80" />Account credentials are sent securely to your API.</div>
        </div>
        <p className="mt-6 text-center text-sm text-slate-500">Already registered? <Link href="/login" className="font-medium text-indigo-300 hover:text-indigo-200">Sign in</Link></p>
      </div>
    </div>
  );
}
