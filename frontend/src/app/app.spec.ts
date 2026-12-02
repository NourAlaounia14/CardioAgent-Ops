import { provideHttpClient } from '@angular/common/http';
import { provideHttpClientTesting, HttpTestingController } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { App } from './app';

describe('App', () => {
  let httpTesting: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    })
      .compileComponents();
    httpTesting = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpTesting.verify();
  });

  it('sends a WAV file, renders the report, and clears the loading state', async () => {
    const fixture = TestBed.createComponent(App);
    fixture.autoDetectChanges();
    const app = fixture.componentInstance;
    app.selectedFile = new File(['audio'], 'sample.wav', { type: 'audio/wav' });
    app.clientPrompt = 'Que suggère ce résultat ?';

    app.analyze();
    const request = httpTesting.expectOne('http://localhost:8002/analyze');
    expect(request.request.method).toBe('POST');
    expect(request.request.body).toBeInstanceOf(FormData);
    expect((request.request.body as FormData).get('file')).toBeInstanceOf(File);
    expect((request.request.body as FormData).get('client_prompt')).toBe(
      'Que suggère ce résultat ?',
    );

    request.flush({
      request_id: 'web-test',
      diagnosis: 'Synthèse de test du signal audio.',
      confidence: 0.87,
      risk_level: 'high',
      audio_features: {
        predicted_class: 'anormal',
        confidence: 0.87,
        probabilities: { normal: 0.13, anormal: 0.87 },
      },
      recommended_actions: [
        'Demandez un avis professionnel pour interpréter ce résultat.',
      ],
      rag_passages: [{
        source: 'ESC test',
        excerpt: 'Passage de référence.',
        similarity_score: 0.9,
      }],
      clinical_recommendations: [],
      audit_notes: 'Validé.',
      timestamp: '2026-12-02T14:00:00Z',
    });
    await fixture.whenStable();

    const compiled = fixture.nativeElement as HTMLElement;
    expect(app.isSubmitting).toBe(false);
    expect(compiled.querySelector('.loading-card')).toBeNull();
    expect(compiled.querySelector('.diagnosis')?.textContent).toContain(
      'Synthèse de test du signal audio.',
    );
    expect(compiled.querySelector('.risk-badge')?.textContent).toContain('Élevé');
    expect(compiled.querySelectorAll('.metric')[2]?.textContent).toContain('Extraits trouvés');
    expect(compiled.querySelector('.model-caution')?.textContent).toContain('ni un diagnostic');
    expect(compiled.querySelector('.action-list')?.textContent).toContain(
      'Demandez un avis professionnel',
    );
    expect(compiled.querySelector('.rag-caution')?.textContent).toContain(
      'ne constituent pas des conseils personnalisés',
    );
  });
});
