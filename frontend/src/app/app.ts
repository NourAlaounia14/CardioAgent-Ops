import { DatePipe, DecimalPipe, PercentPipe } from '@angular/common';
import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { ChangeDetectorRef, Component, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { finalize } from 'rxjs';

interface AudioFeatures {
  predicted_class: string;
  confidence: number;
  probabilities: Record<string, number>;
}

interface ClinicalRecommendation {
  source: string;
  excerpt: string;
  similarity_score: number;
}

interface AnalysisReport {
  request_id: string;
  diagnosis: string;
  confidence: number;
  risk_level: 'low' | 'moderate' | 'high' | 'critical';
  audio_features: AudioFeatures;
  recommended_actions: string[];
  rag_passages: ClinicalRecommendation[];
  clinical_recommendations: ClinicalRecommendation[];
  audit_notes: string | null;
  timestamp: string;
}

@Component({
  imports: [DatePipe, DecimalPipe, FormsModule, PercentPipe],
  selector: 'app-root',
  styleUrl: './app.scss',
  templateUrl: './app.html',
})
export class App {
  private readonly http = inject(HttpClient);
  private readonly changeDetector = inject(ChangeDetectorRef);
  private readonly apiUrl = 'http://localhost:8002/analyze';
  readonly maxUploadBytes = 10 * 1024 * 1024;

  selectedFile: File | null = null;
  clientPrompt = '';
  report: AnalysisReport | null = null;
  errorMessage = '';
  isSubmitting = false;

  onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.item(0) ?? null;
    this.report = null;
    this.errorMessage = '';

    if (!file) {
      this.selectedFile = null;
      return;
    }

    if (!file.name.toLowerCase().endsWith('.wav')) {
      this.selectedFile = null;
      this.errorMessage = 'Choisissez un fichier au format WAV.';
      input.value = '';
      return;
    }

    if (file.size > this.maxUploadBytes) {
      this.selectedFile = null;
      this.errorMessage = 'Le fichier dépasse la limite de 10 Mo.';
      input.value = '';
      return;
    }

    this.selectedFile = file;
  }

  analyze(): void {
    if (!this.selectedFile || this.isSubmitting) {
      return;
    }

    const formData = new FormData();
    formData.append('request_id', `web-${crypto.randomUUID()}`);
    formData.append('client_prompt', this.clientPrompt.trim());
    formData.append('file', this.selectedFile, this.selectedFile.name);
    this.isSubmitting = true;
    this.errorMessage = '';
    this.report = null;

    this.http.post<AnalysisReport>(this.apiUrl, formData).pipe(
      finalize(() => {
        this.isSubmitting = false;
        this.changeDetector.markForCheck();
      }),
    ).subscribe({
      next: (report) => {
        this.report = report;
        this.changeDetector.markForCheck();
      },
      error: (error: HttpErrorResponse) => {
        this.errorMessage = this.describeError(error);
        this.changeDetector.markForCheck();
      },
    });
  }

  riskLabel(level: AnalysisReport['risk_level']): string {
    const labels: Record<AnalysisReport['risk_level'], string> = {
      low: 'Faible',
      moderate: 'Modéré',
      high: 'Élevé',
      critical: 'Critique',
    };
    return labels[level];
  }

  private describeError(error: HttpErrorResponse): string {
    if (typeof error.error?.detail === 'string') {
      return error.error.detail;
    }
    if (error.status === 0) {
      return 'Impossible de joindre l’agent. Vérifiez que Docker Compose fonctionne.';
    }
    return `L’analyse a échoué (HTTP ${error.status}). Réessayez ou consultez les journaux Docker.`;
  }
}
